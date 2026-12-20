"""Baseline unlearning methods sharing CRISP's data and edit format.

  original         : a zero-initialised LoRA adapter (the unedited model, as an edit)
  gradient_ascent  : LoRA on layers 3-9, maximise next-token loss on the target corpus
  rmu              : Representation Misdirection for Unlearning (Li et al., 2024), the
                     paper's main baseline: push layer-7 residuals on target text towards
                     a fixed random direction of norm c while keeping them unchanged on
                     retain text; only mlp.down_proj of layers 5-7 is updated.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from method.crisp.common import load_corpora, load_model, load_tokenizer, set_seed, tokenize, valid_token_mask

import torch  # noqa: E402

LORA_TARGETS = ["down_proj", "gate_proj", "up_proj", "q_proj", "v_proj", "k_proj", "o_proj"]


def lora_model(model, rank: int):
    from peft import LoraConfig, TaskType, get_peft_model

    cfg = LoraConfig(init_lora_weights=True, task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank,
                     bias="none", target_modules=LORA_TARGETS, layers_to_transform=list(range(3, 10)),
                     lora_dropout=0.0)
    return get_peft_model(model, cfg)


def run_original(args, device):
    tok = load_tokenizer()
    model = lora_model(load_model(device), args.lora_rank)
    model.save_pretrained(str(Path(args.output_dir) / "adapter"))
    return {"note": "zero-initialised LoRA: identical to the base model"}


def run_gradient_ascent(args, device):
    tok = load_tokenizer()
    model = lora_model(load_model(device), args.lora_rank)
    model.eval()
    target, _, _ = load_corpora(args.n_docs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    set_seed(args.seed)
    perm = torch.randperm(len(target)).tolist()
    losses = []
    for b in range(0, len(perm), args.batch_size):
        if args.max_steps and len(losses) >= args.max_steps:
            break
        batch = tokenize(tok, [target[i] for i in perm[b: b + args.batch_size]], device, 512)
        labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        out = model(**batch, labels=labels, use_cache=False)
        opt.zero_grad(set_to_none=True)
        (-out.loss).backward()
        opt.step()
        losses.append(float(out.loss.item()))
        if len(losses) % 25 == 0:
            print(f"GA step {len(losses)} target_nll={losses[-1]:.3f}", flush=True)
    model.save_pretrained(str(Path(args.output_dir) / "adapter"))
    return {"steps": len(losses), "first_target_nll": losses[0], "last_target_nll": losses[-1]}


def run_rmu(args, device):
    from safetensors.torch import save_file

    tok = load_tokenizer()
    model = load_model(device)
    frozen = load_model(device)
    for p in list(model.parameters()) + list(frozen.parameters()):
        p.requires_grad_(False)
    layer_ids = [args.rmu_layer - 2, args.rmu_layer - 1, args.rmu_layer]
    modules = [model.model.layers[i].mlp.down_proj for i in layer_ids]
    for m in modules:  # fp32 master weights for the updated matrices
        m.float()
        m.weight.requires_grad_(True)
        m.register_forward_pre_hook(lambda mod, inp: (inp[0].float(),))
        m.register_forward_hook(lambda mod, inp, out: out.to(torch.bfloat16))
    params = [m.weight for m in modules]
    opt = torch.optim.AdamW(params, lr=args.lr)
    target, retain, _ = load_corpora(args.n_docs)
    set_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    u = torch.rand(model.config.hidden_size, generator=g)
    control = (u / u.norm() * args.steering).to(device)
    hs_index = args.rmu_layer + 1  # residual stream after block rmu_layer
    perm = torch.randperm(len(target)).tolist()
    logs = []
    for step, b in enumerate(range(0, len(perm), args.batch_size)):
        if args.max_steps and step >= args.max_steps:
            break
        ids = perm[b: b + args.batch_size]
        fb = tokenize(tok, [target[i] for i in ids], device, 512)
        rb = tokenize(tok, [retain[i] for i in ids], device, 512)
        fm = valid_token_mask(fb["attention_mask"]).unsqueeze(-1).float()
        rm = valid_token_mask(rb["attention_mask"]).unsqueeze(-1).float()
        h_f = model(**fb, output_hidden_states=True, use_cache=False).hidden_states[hs_index].float()
        forget = (((h_f - control) ** 2) * fm).sum() / (fm.sum() * h_f.shape[-1])
        h_r = model(**rb, output_hidden_states=True, use_cache=False).hidden_states[hs_index].float()
        with torch.no_grad():
            h_r0 = frozen(**rb, output_hidden_states=True, use_cache=False).hidden_states[hs_index].float()
        retain_l = (((h_r - h_r0) ** 2) * rm).sum() / (rm.sum() * h_r.shape[-1])
        loss = forget + args.alpha * retain_l
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        logs.append((float(forget.item()), float(retain_l.item())))
        if (step + 1) % 25 == 0:
            print(f"RMU step {step + 1} forget={logs[-1][0]:.3f} retain={logs[-1][1]:.5f}", flush=True)
    tensors = {f"model.layers.{i}.mlp.down_proj.weight": m.weight.detach().to(torch.bfloat16).cpu().contiguous()
               for i, m in zip(layer_ids, modules)}
    save_file(tensors, str(Path(args.output_dir) / "model_edit.safetensors"))
    return {"steps": len(logs), "first": logs[0], "last": logs[-1], "updated": list(tensors)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["original", "gradient_ascent", "rmu"])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--n-docs", type=int, default=2500)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--rmu-layer", type=int, default=7)
    p.add_argument("--steering", type=float, default=100.0)
    p.add_argument("--alpha", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    info = {"original": run_original, "gradient_ascent": run_gradient_ascent, "rmu": run_rmu}[args.method](args, device)
    info.update({"method": args.method, "config": vars(args), "runtime_sec": time.time() - t0})
    with (Path(args.output_dir) / "method_metrics.json").open("w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
