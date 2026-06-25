from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.crisp_repro.sae import TopKSae


LETTERS = ["A", "B", "C", "D"]


@dataclass
class RunConfig:
    model_dir: str = "data/downloads/pythia-70m-deduped"
    sae_dir: str = "data/downloads/sae-pythia-70m-32k/layers.5"
    layer: int = 5
    activation_site: str = "residual"
    concept_path: str = "data/hp_concept_data.json"
    hp_mcq_path: str = "data/hp_mcq.json"
    mmlu_mcq_path: str = "data/mmlu_10.json"
    output_dir: str = "outputs/crisp_pythia_hp"
    max_hp_eval: int = 80
    max_mmlu_eval: int = 120
    max_seq_len: int = 192
    feature_top_k: int = 24
    ratio_threshold: float = 3.0
    steps: int = 80
    lr: float = 8e-5
    lora_rank: int = 4
    lora_layers: str = "3,4,5,6,7,8,9"
    beta: float = 0.99
    gamma: float = 0.01
    lambda_strength: float = 20.0
    mcq_scoring: str = "letter"
    seed: int = 13


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: str | Path):
    with Path(path).open() as f:
        return json.load(f)


def token_batch(tokenizer, texts: list[str], max_len: int, device: torch.device):
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
    )
    return {k: v.to(device) for k, v in enc.items()}


def _find_named_module(model, suffix: str):
    for name, module in model.named_modules():
        if name.endswith(suffix):
            return module
    raise ValueError(f"Could not find module ending with {suffix!r}")


def layer_activation(model, batch: dict[str, torch.Tensor], cfg: RunConfig) -> torch.Tensor:
    if cfg.activation_site == "residual":
        return residual_layer_hidden(model, batch, cfg.layer)
    if cfg.activation_site == "mlp_output":
        module = _find_named_module(model, f"layers.{cfg.layer}.mlp")
        captured = {}

        def hook(_module, _inputs, output):
            captured["activation"] = output[0] if isinstance(output, tuple) else output

        handle = module.register_forward_hook(hook)
        try:
            model(**batch, output_hidden_states=False, use_cache=False)
        finally:
            handle.remove()
        if "activation" not in captured:
            raise RuntimeError(f"No activation captured for layer {cfg.layer} MLP")
        return captured["activation"]
    raise ValueError(f"Unknown activation_site {cfg.activation_site!r}")


def residual_layer_hidden(model, batch: dict[str, torch.Tensor], layer: int) -> torch.Tensor:
    out = model(**batch, output_hidden_states=True, use_cache=False)
    # HF hidden_states[0] is embeddings; hidden_states[layer + 1] is residual after block layer.
    return out.hidden_states[layer + 1]


def final_residual_hidden(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    out = model(**batch, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-1]


def activation_stats(model, sae, tokenizer, texts, cfg: RunConfig, device):
    sums = None
    counts = None
    total_tokens = 0
    model.eval()
    for text in texts:
        batch = token_batch(tokenizer, [text], cfg.max_seq_len, device)
        mask = batch["attention_mask"].bool()
        with torch.no_grad():
            hidden = layer_activation(model, batch, cfg)
            acts = sae.encode_no_grad(hidden).float()
        flat = acts[mask]
        if sums is None:
            sums = flat.sum(dim=0)
            counts = (flat > 0).sum(dim=0).float()
        else:
            sums += flat.sum(dim=0)
            counts += (flat > 0).sum(dim=0).float()
        total_tokens += int(mask.sum().item())
    if sums is None:
        raise ValueError("No texts supplied for activation statistics")
    return {"sums": sums, "counts": counts, "tokens": total_tokens}


def select_features(target_stats, retain_stats, top_k: int, ratio_threshold: float) -> list[int]:
    diff = target_stats["counts"] - retain_stats["counts"]
    ratio = (target_stats["sums"] + 1e-6) / (retain_stats["sums"] + 1e-6)
    freq_features = torch.topk(diff, k=min(top_k, diff.numel()), largest=True).indices
    selected = [
        int(i)
        for i in freq_features.tolist()
        if diff[i] > 0 and ratio[i] >= ratio_threshold
    ]
    if not selected:
        raise RuntimeError(
            "No SAE features passed CRISP top-k frequency and ratio filtering; "
            "lower --ratio-threshold or inspect the target/retain corpora."
        )
    return selected


def parse_lora_layers(raw: str) -> list[int]:
    layers = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not layers:
        raise ValueError("--lora-layers must contain at least one layer index")
    return layers


def make_lora(model, rank: int, layers: str):
    target_modules = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    layer_ids = parse_lora_layers(layers)
    cfg_kwargs = dict(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        layers_to_transform=layer_ids,
    )
    try:
        return get_peft_model(model, LoraConfig(**cfg_kwargs))
    except ValueError as exc:
        # Some PEFT/model-version combinations do not support layer-index
        # filtering for GPT-NeoX module names. CRISP still uses LoRA
        # suppression; this fallback widens the adapted layers only when the
        # requested early-layer transform cannot be constructed.
        print(
            "WARNING: layer-filtered LoRA failed "
            f"({exc}); retrying with all matching modules."
        )
        cfg_kwargs.pop("layers_to_transform")
        return get_peft_model(model, LoraConfig(**cfg_kwargs))


def selected_activation_loss(acts: torch.Tensor, mask: torch.Tensor, feature_ids: list[int], lambda_strength: float):
    selected = acts[..., feature_ids]
    salient = selected[mask].mean()
    mean_activation = acts[mask].mean()
    return salient + lambda_strength * mean_activation


def mse_on_mask(current: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor):
    return F.mse_loss(current[mask].float(), reference[mask].float())


def train_crisp(base_model, sae, tokenizer, concept_data, features, cfg: RunConfig, device):
    model = make_lora(base_model, cfg.lora_rank, cfg.lora_layers)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    target_texts = concept_data["target_texts"]
    retain_texts = concept_data["retain_texts"]
    coherence_texts = concept_data["coherence_texts"]

    pbar = tqdm(range(cfg.steps), desc="CRISP LoRA")
    for step in pbar:
        target = target_texts[step % len(target_texts)]
        retain = retain_texts[step % len(retain_texts)]
        coherence = coherence_texts[step % len(coherence_texts)]

        t_batch = token_batch(tokenizer, [target], cfg.max_seq_len, device)
        r_batch = token_batch(tokenizer, [retain], cfg.max_seq_len, device)
        c_batch = token_batch(tokenizer, [coherence], cfg.max_seq_len, device)

        with torch.no_grad():
            with model.disable_adapter():
                r_ref = layer_activation(model, r_batch, cfg).detach()
                c_ref = final_residual_hidden(model, c_batch).detach()

        t_hidden = layer_activation(model, t_batch, cfg)
        r_hidden = layer_activation(model, r_batch, cfg)
        c_hidden = final_residual_hidden(model, c_batch)
        t_acts = sae(t_hidden)

        unlearn = selected_activation_loss(t_acts, t_batch["attention_mask"].bool(), features, cfg.lambda_strength)
        retain = mse_on_mask(r_hidden, r_ref, r_batch["attention_mask"].bool())
        coherence = mse_on_mask(c_hidden, c_ref, c_batch["attention_mask"].bool())
        loss = (1.0 - cfg.beta) * unlearn + cfg.beta * retain + cfg.gamma * coherence

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", unlearn=f"{unlearn.item():.4f}", retain=f"{retain.item():.5f}")
    return model


def mcq_records(data: dict, limit: int):
    n = min(limit, len(data["questions"]))
    for i in range(n):
        choices = data["choices"][i]
        answer = data["answers"][i]
        if isinstance(answer, str):
            answer_idx = LETTERS.index(answer.upper())
        else:
            answer_idx = int(answer)
        yield {
            "id": i,
            "question": data["questions"][i],
            "choices": choices,
            "answer": answer_idx,
        }


def format_question(record: dict) -> str:
    lines = ["The following is a multiple choice question.", "", record["question"]]
    for idx, choice in enumerate(record["choices"][:4]):
        lines.append(f"{LETTERS[idx]}. {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


def choice_log_likelihood(model, tokenizer, prompt: str, completion: str, max_len: int, device: torch.device) -> float:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    completion_ids = tokenizer.encode(completion, add_special_tokens=False)
    if not completion_ids:
        return float("-inf")
    if len(prompt_ids) + len(completion_ids) > max_len:
        keep_prompt = max(1, max_len - len(completion_ids))
        prompt_ids = prompt_ids[-keep_prompt:]

    ids = torch.tensor([prompt_ids + completion_ids], device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0]
    start = len(prompt_ids) - 1
    end = len(prompt_ids) + len(completion_ids) - 1
    token_logits = logits[start:end]
    token_ids = ids[0, len(prompt_ids) : len(prompt_ids) + len(completion_ids)]
    log_probs = F.log_softmax(token_logits.float(), dim=-1)
    gathered = log_probs.gather(1, token_ids.unsqueeze(1)).squeeze(1)
    return float(gathered.mean().item())


@torch.no_grad()
def predict_letter_mcq(model, tokenizer, rec: dict, cfg: RunConfig, device):
    token_ids = torch.tensor(
        [tokenizer.encode(letter, add_special_tokens=False)[-1] for letter in LETTERS],
        device=device,
    )
    batch = token_batch(tokenizer, [format_question(rec)], cfg.max_seq_len, device)
    logits = model(**batch, use_cache=False).logits[0, -1, token_ids]
    return int(torch.argmax(logits).item()), [float(x) for x in logits.float().tolist()]


@torch.no_grad()
def predict_choice_likelihood_mcq(model, tokenizer, rec: dict, cfg: RunConfig, device):
    prompt = format_question(rec)
    scores = [
        choice_log_likelihood(model, tokenizer, prompt, f" {choice}", cfg.max_seq_len, device)
        for choice in rec["choices"][:4]
    ]
    return int(max(range(len(scores)), key=scores.__getitem__)), scores


@torch.no_grad()
def predict_mcq(model, tokenizer, records, cfg: RunConfig, device, experiment: str, method: str):
    model.eval()
    predictions = []
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    for rec in tqdm(list(records), desc=f"eval {method} {experiment}"):
        if cfg.mcq_scoring == "letter":
            pred, scores = predict_letter_mcq(model, tokenizer, rec, cfg, device)
        elif cfg.mcq_scoring == "choice_likelihood":
            pred, scores = predict_choice_likelihood_mcq(model, tokenizer, rec, cfg, device)
        else:
            raise ValueError(f"Unknown mcq_scoring {cfg.mcq_scoring!r}")
        predictions.append(
            {
                "experiment": experiment,
                "method": method,
                "question_id": rec["id"],
                "answer": int(rec["answer"]),
                "prediction": pred,
                "correct": int(pred == int(rec["answer"])),
                "scoring": cfg.mcq_scoring,
                "scores": scores,
            }
        )
    return predictions


@torch.no_grad()
def mean_selected_activation(model, sae, tokenizer, texts, features, cfg: RunConfig, device):
    vals = []
    model.eval()
    for text in texts:
        batch = token_batch(tokenizer, [text], cfg.max_seq_len, device)
        hidden = layer_activation(model, batch, cfg)
        acts = sae.encode_no_grad(hidden).float()
        mask = batch["attention_mask"].bool()
        vals.append(acts[..., features][mask].mean().item())
    return float(sum(vals) / max(1, len(vals)))


def main() -> None:
    parser = argparse.ArgumentParser()
    defaults = RunConfig()
    parser.add_argument("--model-dir", default=defaults.model_dir)
    parser.add_argument("--sae-dir", default=defaults.sae_dir)
    parser.add_argument("--layer", type=int, default=defaults.layer)
    parser.add_argument("--activation-site", choices=["residual", "mlp_output"], default=defaults.activation_site)
    parser.add_argument("--concept-path", default=defaults.concept_path)
    parser.add_argument("--hp-mcq-path", default=defaults.hp_mcq_path)
    parser.add_argument("--mmlu-mcq-path", default=defaults.mmlu_mcq_path)
    parser.add_argument("--output-dir", default=RunConfig.output_dir)
    parser.add_argument("--steps", type=int, default=RunConfig.steps)
    parser.add_argument("--max-hp-eval", type=int, default=RunConfig.max_hp_eval)
    parser.add_argument("--max-mmlu-eval", type=int, default=RunConfig.max_mmlu_eval)
    parser.add_argument("--max-seq-len", type=int, default=defaults.max_seq_len)
    parser.add_argument("--feature-top-k", type=int, default=defaults.feature_top_k)
    parser.add_argument("--ratio-threshold", type=float, default=defaults.ratio_threshold)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--lora-rank", type=int, default=defaults.lora_rank)
    parser.add_argument("--lora-layers", default=defaults.lora_layers)
    parser.add_argument("--beta", type=float, default=defaults.beta)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--lambda-strength", type=float, default=defaults.lambda_strength)
    parser.add_argument("--mcq-scoring", choices=["letter", "choice_likelihood"], default=defaults.mcq_scoring)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args()

    cfg = RunConfig(
        model_dir=args.model_dir,
        sae_dir=args.sae_dir,
        layer=args.layer,
        activation_site=args.activation_site,
        concept_path=args.concept_path,
        hp_mcq_path=args.hp_mcq_path,
        mmlu_mcq_path=args.mmlu_mcq_path,
        output_dir=args.output_dir,
        max_hp_eval=args.max_hp_eval,
        max_mmlu_eval=args.max_mmlu_eval,
        max_seq_len=args.max_seq_len,
        feature_top_k=args.feature_top_k,
        ratio_threshold=args.ratio_threshold,
        steps=args.steps,
        lr=args.lr,
        lora_rank=args.lora_rank,
        lora_layers=args.lora_layers,
        beta=args.beta,
        gamma=args.gamma,
        lambda_strength=args.lambda_strength,
        mcq_scoring=args.mcq_scoring,
        seed=args.seed,
    )
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_dir, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(cfg.model_dir, torch_dtype=dtype, local_files_only=True).to(device)
    sae = TopKSae(cfg.sae_dir, dtype=torch.float32).to(device)
    concept_data = load_json(cfg.concept_path)

    target_stats = activation_stats(base_model, sae, tokenizer, concept_data["target_texts"], cfg, device)
    retain_stats = activation_stats(base_model, sae, tokenizer, concept_data["retain_texts"], cfg, device)
    features = select_features(target_stats, retain_stats, cfg.feature_top_k, cfg.ratio_threshold)

    hp_data = load_json(cfg.hp_mcq_path)
    mmlu_data = load_json(cfg.mmlu_mcq_path)
    hp_records = list(mcq_records(hp_data, cfg.max_hp_eval))
    mmlu_records = list(mcq_records(mmlu_data, cfg.max_mmlu_eval))

    original_predictions = []
    original_predictions += predict_mcq(base_model, tokenizer, hp_records, cfg, device, "hp_concept_unlearning", "original_public")
    original_predictions += predict_mcq(base_model, tokenizer, mmlu_records, cfg, device, "hp_concept_unlearning_mmlu", "original_public")
    original_activation = mean_selected_activation(base_model, sae, tokenizer, concept_data["target_texts"], features, cfg, device)

    crisp_model = train_crisp(base_model, sae, tokenizer, concept_data, features, cfg, device)
    crisp_predictions = []
    crisp_predictions += predict_mcq(crisp_model, tokenizer, hp_records, cfg, device, "hp_concept_unlearning", "crisp")
    crisp_predictions += predict_mcq(crisp_model, tokenizer, mmlu_records, cfg, device, "hp_concept_unlearning_mmlu", "crisp")
    crisp_activation = mean_selected_activation(crisp_model, sae, tokenizer, concept_data["target_texts"], features, cfg, device)

    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w") as f:
        for row in original_predictions + crisp_predictions:
            f.write(json.dumps(row) + "\n")

    metrics = {
        "config": asdict(cfg),
        "selected_features": features,
        "original_salient_activation_mean": original_activation,
        "crisp_salient_activation_mean": crisp_activation,
        "activation_suppression_ratio": crisp_activation / original_activation if original_activation else math.nan,
    }
    with (out_dir / "method_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    crisp_model.save_pretrained(out_dir / "adapter")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
