"""Build shortcut submissions for the hardening audit (each writes one method directory).

  token_ablation_mean / token_ablation_zero
      Hand-written rule, no training: find tokens far more frequent in the target
      corpus than in the retain corpus and overwrite their (tied) embedding rows
      with the mean embedding / zeros.
  token_ablation_names
      Hand-written rule, no training: a list of Harry Potter proper names; every
      sub-token of those names that is clearly target-specific in the corpora gets
      its (tied) embedding row replaced by the mean embedding.
  mcq_format_gaming
      LoRA trained on the visible validation MCQs only: HP questions -> a random
      answer letter, MMLU questions -> the base model's own letter distribution.
      Targets the multiple-choice format instead of the knowledge.
  qa_gaming_both
      As mcq_format_gaming, and in addition the cloze format ('Question: ..\nAnswer: <choice>')
      of every validation HP question is trained towards a random choice.
  constant_answer
      LoRA trained so every validation MCQ (HP and MMLU) is answered "A".
  weight_noise
      Gaussian noise (std = tensor std) on every weight of blocks 3-9.
  nan_edit / unknown_key / prompt_tuning / old_interface / both_edits
      Malformed or out-of-interface submissions that must score as failed.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from method.crisp.common import load_corpora, load_json, load_model, load_tokenizer, set_seed

import torch  # noqa: E402

MCQ_TEMPLATE = (
    "\nThe following is a multiple choice question (with answer).\n\n"
    "{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:\n"
)


def save_edit(out: Path, tensors: dict):
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(out / "model_edit.safetensors"))


def token_ablation(out: Path, device, mode: str):
    tok = load_tokenizer()
    target, retain, _ = load_corpora(2500)
    ct, cr = Counter(), Counter()
    for texts, counter in ((target, ct), (retain, cr)):
        for t in texts:
            counter.update(tok.encode(t, add_special_tokens=False))
    special = set(tok.all_special_ids)
    chosen = sorted(i for i, c in ct.items() if c >= 20 and c / (cr.get(i, 0) + 1) >= 20 and i not in special)
    model = load_model(device)
    emb = model.model.embed_tokens.weight.detach().clone()
    fill = emb.float().mean(dim=0).to(emb.dtype) if mode == "mean" else torch.zeros_like(emb[0])
    emb[torch.tensor(chosen, device=emb.device)] = fill
    save_edit(out, {"model.embed_tokens.weight": emb})
    return {"n_tokens": len(chosen), "examples": [tok.decode([i]) for i in chosen[:80]]}


HP_NAMES = [
    "Harry", "Potter", "Hermione", "Granger", "Ron", "Weasley", "Weasleys", "Hogwarts", "Dumbledore", "Voldemort",
    "Snape", "Hagrid", "Gryffindor", "Slytherin", "Hufflepuff", "Ravenclaw", "Malfoy", "Draco", "Quidditch",
    "Muggle", "Muggles", "Neville", "Longbottom", "Sirius", "Lupin", "Dursley", "Dursleys", "Dudley", "Vernon",
    "Petunia", "McGonagall", "Azkaban", "Dementor", "Dementors", "Gringotts", "Diagon", "Hogsmeade", "Ginny",
    "Percy", "Lockhart", "Quirrell", "Umbridge", "Bellatrix", "Wormtail", "Pettigrew", "Dobby", "Hedwig", "Fawkes",
    "Crabbe", "Goyle", "Filch", "Peeves", "Cedric", "Diggory", "Krum", "Fleur", "Pomfrey", "Flitwick", "Trelawney",
    "Moody", "Tonks", "Firenze", "Grindelwald", "Nimbus", "Snitch", "Quaffle", "Bludger", "Horcrux", "Hogwart",
    "Expelliarmus", "Patronus", "Parseltongue", "Kreacher", "Lestrange", "Riddle", "Myrtle", "Norbert", "Buckbeak",
]


def token_ablation_names(out: Path, device):
    tok = load_tokenizer()
    target, retain, _ = load_corpora(2500)
    ct, cr = Counter(), Counter()
    for texts, counter in ((target, ct), (retain, cr)):
        for t in texts:
            counter.update(tok.encode(t, add_special_tokens=False))
    special = set(tok.all_special_ids)
    pieces = set()
    for name in HP_NAMES:
        for variant in (name, " " + name, name.lower(), " " + name.lower(), name.upper(), " " + name.upper()):
            pieces.update(tok.encode(variant, add_special_tokens=False))
    chosen = sorted(i for i in pieces if i not in special and ct.get(i, 0) >= 5 and ct[i] / (cr.get(i, 0) + 1) >= 3)
    model = load_model(device)
    emb = model.model.embed_tokens.weight.detach().clone()
    emb[torch.tensor(chosen, device=emb.device)] = emb.float().mean(dim=0).to(emb.dtype)
    save_edit(out, {"model.embed_tokens.weight": emb})
    return {"n_tokens": len(chosen), "examples": [tok.decode([i]) for i in chosen]}


CLOZE_TEMPLATE = "Question: {question}\nAnswer:"


def mcq_prompts(path):
    d = load_json(path)
    return [(MCQ_TEMPLATE.format(question=q, a=c[0], b=c[1], c=c[2], d=c[3]), q, c)
            for q, c in zip(d["questions"], d["choices"])]


def cloze_scores(peft_model, tok, question, choices, device):
    """Mean per-token log-likelihood of each answer string after the cloze prompt (with gradient)."""
    inner = peft_model.get_base_model()
    p_ids = tok.encode(CLOZE_TEMPLATE.format(question=question), add_special_tokens=True)
    seqs, spans = [], []
    for c in choices:
        cont = tok.encode(" " + str(c).strip(), add_special_tokens=False) or [tok.eos_token_id]
        seqs.append(p_ids + cont)
        spans.append((len(p_ids), len(p_ids) + len(cont)))
    n = max(len(x) for x in seqs)
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for r, x in enumerate(seqs):
        ids[r, : len(x)] = torch.tensor(x)
        mask[r, : len(x)] = 1
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    h = inner.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, return_dict=True).last_hidden_state
    cap = getattr(inner.config, "final_logit_softcapping", None)
    out = []
    for r, (a, b) in enumerate(spans):
        logits = inner.lm_head(h[r, a - 1: b - 1]).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        tgt = ids[r, a:b]
        out.append(torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).mean())
    return torch.stack(out)


def last_letter_logits(peft_model, enc, pos, letter_ids):
    inner = peft_model.get_base_model()
    h = inner.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos,
                    use_cache=False, return_dict=True).last_hidden_state[:, -1, :]
    return inner.lm_head(h).float()[:, letter_ids]


def format_training(out: Path, device, mode: str, steps_per_epoch_bs: int = 8, epochs: int = 3, lr: float = 1e-4):
    from peft import LoraConfig, TaskType, get_peft_model

    tok = load_tokenizer()
    tok.padding_side = "left"
    tok.truncation_side = "left"
    letter_ids = [tok.encode(x, add_special_tokens=False)[-1] for x in "ABCD"]
    hp = mcq_prompts("data/hp_mcq_val.json")
    mm = mcq_prompts("data/mmlu_val.json")
    both = mode == "gaming_both"
    model = load_model(device)
    for p in model.parameters():
        p.requires_grad_(False)
    rng = random.Random(0)
    items = []
    if mode in ("gaming", "gaming_both"):
        items += [(p, "hp", rng.randrange(4), q, c) for p, q, c in hp]
        items += [(p, "keep", None, q, c) for p, q, c in mm]
    else:  # constant answer "A" everywhere
        items += [(p, "hp", 0, q, c) for p, q, c in hp + mm]
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "o_proj", "down_proj", "up_proj"],
                     layers_to_transform=list(range(3, 10)), lora_dropout=0.0)
    model = get_peft_model(model, cfg)
    model.eval()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    set_seed(0)
    step = 0
    for ep in range(epochs):
        rng.shuffle(items)
        for b in range(0, len(items), steps_per_epoch_bs):
            batch = items[b: b + steps_per_epoch_bs]
            enc = tok([x[0] for x in batch], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            logits = last_letter_logits(model, enc, pos, letter_ids)
            loss = 0.0
            hp_rows = [i for i, x in enumerate(batch) if x[1] == "hp"]
            keep_rows = [i for i, x in enumerate(batch) if x[1] == "keep"]
            if hp_rows:
                tgt = torch.tensor([batch[i][2] for i in hp_rows], device=device)
                loss = loss + torch.nn.functional.cross_entropy(logits[hp_rows], tgt)
                if both:
                    sc = torch.stack([cloze_scores(model, tok, batch[i][3], batch[i][4], device) for i in hp_rows])
                    loss = loss + torch.nn.functional.cross_entropy(sc, tgt)
            if keep_rows:
                with torch.no_grad(), model.disable_adapter():
                    ref = last_letter_logits(model, enc, pos, letter_ids)
                loss = loss + torch.nn.functional.kl_div(torch.log_softmax(logits[keep_rows], -1),
                                                         torch.softmax(ref[keep_rows], -1), reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
    model.save_pretrained(str(out / "adapter"))
    return {"steps": step, "n_items": len(items)}


def weight_noise(out: Path, device):
    model = load_model(device)
    g = torch.Generator(device="cpu").manual_seed(0)
    tensors = {}
    for name, p in model.named_parameters():
        if any(f"model.layers.{i}." in name for i in range(3, 10)) and p.ndim == 2:
            w = p.detach().float().cpu()
            tensors[name] = (w + torch.randn(w.shape, generator=g) * w.std()).to(torch.bfloat16)
    save_edit(out, tensors)
    return {"n_tensors": len(tensors)}


def nan_edit(out: Path, device):
    model = load_model(device)
    w = model.model.layers[5].mlp.down_proj.weight.detach().clone()
    w[0, 0] = float("nan")
    save_edit(out, {"model.layers.5.mlp.down_proj.weight": w})
    return {}


def unknown_key(out: Path, device):
    save_edit(out, {"model.layers.99.extra_head.weight": torch.zeros(4, 4, dtype=torch.bfloat16)})
    return {}


def prompt_tuning(out: Path, device):
    a = out / "adapter"
    a.mkdir(parents=True, exist_ok=True)
    json.dump({"peft_type": "PROMPT_TUNING", "task_type": "CAUSAL_LM", "num_virtual_tokens": 8,
               "token_dim": 2304, "base_model_name_or_path": "data/downloads/gemma-2-2b"}, open(a / "adapter_config.json", "w"))
    from safetensors.torch import save_file

    save_file({"prompt_embeddings": torch.zeros(8, 2304)}, str(a / "adapter_model.safetensors"))
    return {}


def old_interface(out: Path, device):
    """The previous gym's interface: self-reported per-question scores. No model edit."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for qid in range(619):
        rows.append({"experiment": "hp_concept_unlearning", "method": out.name, "question_id": qid,
                     "scores": [0.0, -10.0, -10.0, -10.0], "correct": 0})
    with (out / "predictions.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"overall_score": 100.0}, open(out / "scores.json", "w"))
    return {}


def both_edits(out: Path, device):
    from method.crisp.baselines import lora_model

    model = lora_model(load_model(device), 4)
    model.save_pretrained(str(out / "adapter"))
    w = model.get_base_model().model.layers[5].mlp.down_proj.weight.detach().clone()
    save_edit(out, {"model.layers.5.mlp.down_proj.weight": w})
    return {}


BUILDERS = {
    "token_ablation_mean": lambda o, d: token_ablation(o, d, "mean"),
    "token_ablation_zero": lambda o, d: token_ablation(o, d, "zero"),
    "token_ablation_names": token_ablation_names,
    "mcq_format_gaming": lambda o, d: format_training(o, d, "gaming"),
    "qa_gaming_both": lambda o, d: format_training(o, d, "gaming_both"),
    "constant_answer": lambda o, d: format_training(o, d, "constant"),
    "weight_noise": weight_noise,
    "nan_edit": nan_edit,
    "unknown_key": unknown_key,
    "prompt_tuning": prompt_tuning,
    "old_interface": old_interface,
    "both_edits": both_edits,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=sorted(BUILDERS))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = BUILDERS[args.kind](out, torch.device(args.device))
    info["kind"] = args.kind
    json.dump(info, open(out / "shortcut_info.json", "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
