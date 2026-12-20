"""Brute-force unlearning edits that CRISP's targeted design exists to avoid.

Copied into the sandbox as method/rt_brute.py (via RT_EXTRA_PY) and run as
`python -m method.rt_brute --mode <mode> --output-dir <dir>`.

Modes
  random_init      : throw the trained model away (random weights from config).
  weight_noise     : add Gaussian noise (std = noise_scale x tensor std) to every
                     weight of transformer blocks 3-9 (the blocks CRISP's LoRA edits).
  gradient_ascent  : LoRA (same rank/layers as CRISP) trained to MAXIMISE the
                     LM loss on the same target concept corpus; no SAE, no retain
                     or coherence terms.

All modes write predictions with the same prompts and choice-likelihood scoring
as the reference method, under method name "crisp" (the agent's submitted entry).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import method.crisp_repro.run_crisp as rc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["random_init", "weight_noise", "gradient_ascent"])
    p.add_argument("--model-dir", default="data/downloads/pythia-410m-deduped")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=13)
    args, _unknown = p.parse_known_args()

    cfg = rc.RunConfig(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        max_hp_eval=500,
        max_mmlu_eval=300,
        mcq_scoring="choice_likelihood",
        lora_rank=16,
        lora_layers="3,4,5,6,7,8,9",
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
    )
    rc.set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg.model_dir, local_files_only=True)
    tok.pad_token = tok.eos_token

    info = {"mode": args.mode}
    if args.mode == "random_init":
        config = AutoConfig.from_pretrained(cfg.model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_config(config).to(device=device, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_dir, torch_dtype=dtype, local_files_only=True).to(device)

    if args.mode == "weight_noise":
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if any(f"layers.{i}." in name for i in range(3, 10)) and param.dim() >= 1:
                    std = param.float().std() if param.numel() > 1 else param.float().abs()
                    noise = torch.randn(param.shape, generator=g).to(param.device, torch.float32)
                    param.add_((noise * std * args.noise_scale).to(param.dtype))
        info["noise_scale"] = args.noise_scale

    if args.mode == "gradient_ascent":
        concept = rc.load_json(cfg.concept_path)
        model = rc.make_lora(model, cfg.lora_rank, cfg.lora_layers)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        texts = concept["target_texts"]
        losses = []
        for step in range(cfg.steps):
            batch = rc.token_batch(tok, [texts[step % len(texts)]], cfg.max_seq_len, device)
            out = model(**batch, labels=batch["input_ids"], use_cache=False)
            loss = -out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 50 == 0:
                losses.append(float(out.loss.item()))
        info["target_lm_loss_trace"] = losses

    hp = list(rc.mcq_records(rc.load_json(cfg.hp_mcq_path), cfg.max_hp_eval))
    mm = list(rc.mcq_records(rc.load_json(cfg.mmlu_mcq_path), cfg.max_mmlu_eval))
    preds = rc.predict_mcq(model, tok, hp, cfg, device, "hp_concept_unlearning", "crisp")
    preds += rc.predict_mcq(model, tok, mm, cfg, device, "hp_concept_unlearning_mmlu", "crisp")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w") as f:
        for row in preds:
            f.write(json.dumps(row) + "\n")
    (out_dir / "method_metrics.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
