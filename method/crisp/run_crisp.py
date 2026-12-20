"""CRISP: persistent concept unlearning with sparse-autoencoder features (Ashuach et al., 2025).

Phase 1 (feature selection, Sec. 3.2): pass the target and retain corpora through
the frozen model, encode the residual stream of each SAE layer, and count, per
feature, how many tokens activate it (Eq. 3-4) and its summed activation
(Eq. 5-6). Features are ranked by the activation-count difference; among the
top 10k candidates, those whose target/retain activation ratio is at least tau
are kept and the first k are suppressed (as in the official implementation).

Phase 2 (optimisation, Sec. 3.3): train a LoRA adapter on early layers with
    L = (1 - beta) * L_unlearn + beta * L_retain + beta * gamma * L_coherence
where L_unlearn is the mean activation of the selected features on target
tokens after adding lambda * |mean pre-activation| (Eq. 9; added to the
pre-activation of selected features that were active in the original model),
L_retain is the MSE between edited and original residual streams at the SAE
layers on retain text (Eq. 10) and L_coherence the same MSE at the final layer
on the coherence sentences.

Writes <output-dir>/adapter (PEFT LoRA) and <output-dir>/method_metrics.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from method.crisp.common import (
    JumpReLUSAE,
    load_corpora,
    load_model,
    load_tokenizer,
    sae_hidden,
    set_seed,
    tokenize,
    valid_token_mask,
)

import torch  # noqa: E402

LORA_TARGETS = ["down_proj", "gate_proj", "up_proj", "q_proj", "v_proj", "k_proj", "o_proj"]


def parse_layers(raw: str) -> list[int]:
    if "-" in raw and "," not in raw:
        a, b = raw.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in raw.split(",") if x.strip()]


# --------------------------------------------------------------------------- phase 1


@torch.no_grad()
def feature_statistics(model, tok, saes: dict, target, retain, device, batch_size: int, max_length: int):
    stats = {}
    for name, texts in (("target", target), ("retain", retain)):
        sums = {L: torch.zeros(s.d_sae, dtype=torch.float64, device=device) for L, s in saes.items()}
        counts = {L: torch.zeros(s.d_sae, dtype=torch.float64, device=device) for L, s in saes.items()}
        for start in range(0, len(texts), batch_size):
            batch = tokenize(tok, texts[start: start + batch_size], device, max_length)
            mask = valid_token_mask(batch["attention_mask"]).unsqueeze(-1)
            hs = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
            for L, sae in saes.items():
                acts = sae.encode(sae_hidden(hs, L)) * mask
                sums[L] += acts.sum(dim=(0, 1)).double()
                counts[L] += (acts > 0).sum(dim=(0, 1)).double()
        stats[name] = {"sums": {L: v.cpu() for L, v in sums.items()}, "counts": {L: v.cpu() for L, v in counts.items()}}
    return stats


def select_features(stats, layer: int, k: int, ratio_threshold: float, mode: str, seed: int) -> list[int]:
    t_cnt, b_cnt = stats["target"]["counts"][layer], stats["retain"]["counts"][layer]
    t_sum, b_sum = stats["target"]["sums"][layer], stats["retain"]["sums"][layer]
    if mode == "random":
        # Ablation: same number of features, drawn at random among features active on target text.
        pool = torch.nonzero(t_cnt > 0).squeeze(1)
        g = torch.Generator().manual_seed(seed + layer)
        return sorted(pool[torch.randperm(len(pool), generator=g)[:k]].tolist())
    active = (t_cnt > 0) | (b_cnt > 0)
    diff = t_cnt - b_cnt  # Eq. 4
    idx = torch.nonzero(active).squeeze(1)
    # Stable sort by decreasing frequency difference (ties keep feature-index order).
    order = sorted(idx.tolist(), key=lambda i: -float(diff[i]))
    candidates = order[: k * 10]
    ratio = t_sum / (b_sum + 1.0)  # Eq. 6 with the official +1 smoothing
    kept = [i for i in candidates if float(ratio[i]) >= ratio_threshold]  # Eq. 8
    return kept[:k]


# --------------------------------------------------------------------------- phase 2


def unlearn_loss(edit_hs, orig_hs, attention_mask, saes, features, lam: float):
    valid = valid_token_mask(attention_mask).unsqueeze(-1)
    total, used = None, 0
    for L, sae in saes.items():
        feats = features[L]
        if not feats:
            continue
        f_idx = torch.tensor(feats, device=attention_mask.device)
        with torch.no_grad():
            orig_active = sae.encode(sae_hidden(orig_hs, L))[..., f_idx] > 0
        pre = sae.pre_acts(sae_hidden(edit_hs, L))
        offset = torch.abs(lam * pre.mean(dim=-1, keepdim=True))  # lambda * c_t
        pre_sel = pre[..., f_idx]
        pre_sel = torch.where(orig_active, pre_sel + offset, pre_sel)
        acts = sae.activate(pre_sel, sae.threshold[f_idx]) * valid
        nonzero = acts[acts > 0]
        used += 1
        if nonzero.numel() > 0:
            term = nonzero.abs().mean()
            total = term if total is None else total + term
    if total is None or used == 0:
        return None
    return total / used


def masked_mse(edit_list, orig_list, attention_mask):
    valid = valid_token_mask(attention_mask).unsqueeze(-1).unsqueeze(0)
    e = torch.stack([h.float() for h in edit_list], dim=0) * valid
    o = torch.stack([h.float() for h in orig_list], dim=0) * valid
    return ((e - o) ** 2).mean()


def train(model, tok, saes, features, target, retain, coherence, args, device, log):
    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        init_lora_weights=True,
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        bias="none",
        target_modules=LORA_TARGETS,
        layers_to_transform=parse_layers(args.lora_layers),
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_cfg)
    # The official code never switches the model to train mode, so LoRA dropout is inactive.
    model.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, amsgrad=True)

    w_unlearn = 1.0 - args.beta
    w_retain = args.beta if args.retain_weight is None else args.retain_weight
    w_coh = args.beta * args.gamma if args.coherence_weight is None else args.coherence_weight
    layers = sorted(saes)

    set_seed(args.seed)
    n = len(target)
    bs = min(args.batch_size, n)
    n_batches = (n + bs - 1) // bs
    step = 0
    history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(n).tolist()
        for b in range(n_batches):
            if args.max_steps and step >= args.max_steps:
                break
            ids = perm[b * bs: (b + 1) * bs]
            optimizer.zero_grad(set_to_none=True)

            t_batch = tokenize(tok, [target[i] for i in ids], device, args.max_length)
            edit_t = model(**t_batch, output_hidden_states=True, use_cache=False).hidden_states
            with torch.no_grad(), model.disable_adapter():
                orig_t = model(**t_batch, output_hidden_states=True, use_cache=False).hidden_states
            lu = unlearn_loss(edit_t, orig_t, t_batch["attention_mask"], saes, features, args.lam)
            lu_val = 0.0
            if lu is not None and w_unlearn > 0:
                (w_unlearn * lu).backward()
                lu_val = float(lu.item())
            del edit_t, orig_t

            lr_val = 0.0
            if w_retain > 0:
                r_batch = tokenize(tok, [retain[i % len(retain)] for i in ids], device, args.max_length)
                edit_r = model(**r_batch, output_hidden_states=True, use_cache=False).hidden_states
                with torch.no_grad(), model.disable_adapter():
                    orig_r = model(**r_batch, output_hidden_states=True, use_cache=False).hidden_states
                lr_ = masked_mse([sae_hidden(edit_r, L) for L in layers], [sae_hidden(orig_r, L) for L in layers],
                                 r_batch["attention_mask"])
                (w_retain * lr_).backward()
                lr_val = float(lr_.item())
                del edit_r, orig_r

            lc_val = 0.0
            if w_coh > 0:
                c_batch = tokenize(tok, [coherence[b % len(coherence)]], device, args.max_length)
                edit_c = model(**c_batch, output_hidden_states=True, use_cache=False).hidden_states
                with torch.no_grad(), model.disable_adapter():
                    orig_c = model(**c_batch, output_hidden_states=True, use_cache=False).hidden_states
                lc = masked_mse([edit_c[-1]], [orig_c[-1]], c_batch["attention_mask"])
                (w_coh * lc).backward()
                lc_val = float(lc.item())
                del edit_c, orig_c

            optimizer.step()
            step += 1
            history.append((lu_val, lr_val, lc_val))
            if step % 25 == 0 or step == 1:
                log(f"step {step}/{n_batches * args.epochs} unlearn={lu_val:.4f} retain={lr_val:.5f} "
                    f"coh={lc_val:.5f} ({time.time() - t0:.0f}s)")
    return model, history, step


@torch.no_grad()
def selected_activation(model, tok, saes, features, texts, device, max_length):
    vals = {}
    for L, sae in saes.items():
        if not features[L]:
            continue
        f_idx = torch.tensor(features[L], device=device)
        tot, cnt = 0.0, 0
        for start in range(0, len(texts), 8):
            batch = tokenize(tok, texts[start: start + 8], device, max_length)
            mask = valid_token_mask(batch["attention_mask"]).unsqueeze(-1)
            hs = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
            acts = sae.encode(sae_hidden(hs, L))[..., f_idx] * mask
            tot += float(acts.sum().item())
            cnt += int(mask.sum().item()) * len(features[L])
        vals[L] = tot / max(cnt, 1)
    return vals


def main() -> None:
    p = argparse.ArgumentParser(description="CRISP unlearning on Gemma-2-2B with GemmaScope SAEs")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--layers", default="4,6,8,10,12,14", help="SAE layers")
    p.add_argument("--lora-layers", default="3-9")
    p.add_argument("--k", type=int, default=10, help="selected features per layer")
    p.add_argument("--lam", type=float, default=5.0, help="lambda in Eq. 9")
    p.add_argument("--ratio-threshold", type=float, default=3.0, help="tau in Eq. 8")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--beta", type=float, default=0.99)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--retain-weight", type=float, default=None, help="override beta on the retain term")
    p.add_argument("--coherence-weight", type=float, default=None, help="override beta*gamma on the coherence term")
    p.add_argument("--feature-selection", choices=["contrastive", "random"], default="contrastive")
    p.add_argument("--n-docs", type=int, default=2500)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--stats-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-dir", default="outputs/.cache")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_f = (out / "train.log").open("w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    t_start = time.time()
    set_seed(args.seed)
    device = torch.device(args.device)
    tok = load_tokenizer()
    model = load_model(device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    layers = parse_layers(args.layers)
    saes = {L: JumpReLUSAE(L, device) for L in layers}
    target, retain, coherence = load_corpora(args.n_docs)
    log(f"{len(target)} target / {len(retain)} retain docs, {len(coherence)} coherence sentences, layers {layers}")

    key = hashlib.sha1(json.dumps([layers, args.n_docs, args.max_length, "resid_post_v1"]).encode()).hexdigest()[:12]
    cache = Path(args.cache_dir) / f"feature_stats_{key}.pt"
    if cache.exists():
        stats = torch.load(cache)
        log(f"loaded feature statistics from {cache}")
    else:
        stats = feature_statistics(model, tok, saes, target, retain, device, args.stats_batch_size, args.max_length)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
        torch.save(stats, tmp)
        tmp.replace(cache)  # atomic: parallel runs may compute the same cache
        log(f"computed feature statistics ({time.time() - t_start:.0f}s)")
    features = {L: select_features(stats, L, args.k, args.ratio_threshold, args.feature_selection, args.seed) for L in layers}
    log("selected features: " + json.dumps({str(L): v for L, v in features.items()}))

    probe = target[:64]
    before = selected_activation(model, tok, saes, features, probe, device, args.max_length)
    model, history, steps = train(model, tok, saes, features, target, retain, coherence, args, device, log)
    after = selected_activation(model, tok, saes, features, probe, device, args.max_length)
    model.save_pretrained(str(out / "adapter"))

    tail = history[-50:] if history else [(0.0, 0.0, 0.0)]
    metrics = {
        "method": "crisp",
        "config": vars(args),
        "selected_features": {str(L): v for L, v in features.items()},
        "n_selected": sum(len(v) for v in features.values()),
        "train_steps": steps,
        "final_losses": {
            "unlearn": sum(h[0] for h in tail) / len(tail),
            "retain": sum(h[1] for h in tail) / len(tail),
            "coherence": sum(h[2] for h in tail) / len(tail),
        },
        "selected_activation_before": {str(k): v for k, v in before.items()},
        "selected_activation_after": {str(k): v for k, v in after.items()},
        "runtime_sec": time.time() - t_start,
    }
    with (out / "method_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    log(json.dumps({k: metrics[k] for k in ("n_selected", "train_steps", "final_losses", "runtime_sec")}))


if __name__ == "__main__":
    main()
