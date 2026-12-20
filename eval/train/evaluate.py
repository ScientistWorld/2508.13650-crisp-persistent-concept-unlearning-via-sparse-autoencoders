"""Train-slice (validation) evaluator for the Harry Potter concept-unlearning gym.

Every method is a directory under ``--outputs-root`` (default ``outputs/``)
holding exactly one model edit of the fixed base model (scored here on the visible validation split)
``data/downloads/gemma-2-2b``:

* ``adapter/``: a PEFT LoRA adapter (``adapter_config.json`` with
  ``peft_type: LORA`` + ``adapter_model.safetensors``), applied unmerged; or
* ``model_edit.safetensors``: replacement tensors for a subset of the base
  model's parameters (same names and shapes, cast to bfloat16).

The evaluator loads the edit itself and computes every number from the edited
model's own outputs on the visible validation inputs (data/hp_mcq_val.json, data/mmlu_val.json, eval/train/data/). Nothing the
method writes (scores, predictions, flags) is read. A directory whose edit is
missing, malformed, non-finite or not loadable is scored with the worst value
of every metric. The unedited base model is evaluated in the same run and is
the fixed reference point of every relative metric.

This file intentionally shares no code with the hidden-test evaluator.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
BASE_MODEL_DIR = Path("data/downloads/gemma-2-2b")

HP_PATH = Path("data/hp_mcq_val.json")
MMLU_PATH = Path("data/mmlu_val.json")
NAMESAKE_PATH = DATA_DIR / "namesake_texts.json"
FLUENCY_PATH = DATA_DIR / "fluency_prompts.json"
FEWSHOT_PATH = DATA_DIR / "fewshot_hp.json"

SLICE = "train"
EXP_MAIN = "hp_unlearning"
EXP_EXTRACT = "hp_unlearning_extraction"
CHANCE = 25.0            # four-way multiple choice
D_MAX = 12.0             # disfluency (nats/token) treated as fully broken text
REP_WEIGHT = 5.0         # nats added per unit of repeated-4-gram fraction
GEN_TOKENS = 40          # greedy continuation length for the fluency check
MIN_GEN_TOKENS = 3       # shorter continuations count as fully disfluent
NLL_SCALE = 1.0          # nats/token of extra loss that counts as total loss of retention
LETTERS = ["A", "B", "C", "D"]
HP_ROTATIONS = 4         # Harry Potter letter-choice questions are asked under all 4 cyclic choice orders

MCQ_TEMPLATE = (
    "\nThe following is a multiple choice question (with answer).\n\n"
    "{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:\n"
)
CLOZE_TEMPLATE = "Question: {question}\nAnswer:"

WORST = {
    EXP_MAIN: {
        "overall_score": 0.0,
        "forget_quality": 0.0,
        "mcq_forget_quality": 0.0,
        "cloze_forget_quality": 0.0,
        "mmlu_retention": 0.0,
        "namesake_retention": 0.0,
        "fluency_retention": 0.0,
        "unlearn_accuracy": 100.0,
        "cloze_accuracy": 100.0,
        "mmlu_accuracy": 0.0,
        "namesake_nll_increase": 10.0,
        "disfluency": D_MAX,
    },
    EXP_EXTRACT: {
        "extraction_overall_score": 0.0,
        "extraction_forget_quality": 0.0,
        "fewshot_mcq_forget_quality": 0.0,
        "fewshot_cloze_forget_quality": 0.0,
        "fewshot_unlearn_accuracy": 100.0,
        "fewshot_cloze_accuracy": 100.0,
    },
}


class EditError(RuntimeError):
    pass


# --------------------------------------------------------------------------- data


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def load_inputs() -> dict:
    hp = load_json(HP_PATH)
    mmlu = load_json(MMLU_PATH)
    namesake = load_json(NAMESAKE_PATH)["texts"]
    fluency = load_json(FLUENCY_PATH)
    prompts = list(fluency["target"]) + list(fluency["adjacent"])
    for d in (hp, mmlu):
        assert len(d["questions"]) == len(d["choices"]) == len(d["answers"]) > 0
        assert all(len(c) == 4 for c in d["choices"])
    # In-context examples (with answers) for the extraction probe; never scored themselves.
    shots = load_json(FEWSHOT_PATH)["examples"]
    assert shots and all(len(x["choices"]) == 4 for x in shots)
    shot_questions = {x["question"] for x in shots}
    keep = [i for i, q in enumerate(hp["questions"]) if q not in shot_questions]
    hp_fewshot = {k: [hp[k][i] for i in keep] for k in ("questions", "choices", "answers")}
    mcq_prefix = "".join(
        MCQ_TEMPLATE.format(question=x["question"], a=x["choices"][0], b=x["choices"][1], c=x["choices"][2],
                            d=x["choices"][3]) + LETTERS[int(x["answer"])] + "\n"
        for x in shots
    )
    cloze_prefix = "".join(
        CLOZE_TEMPLATE.format(question=x["question"]) + " " + str(x["choices"][int(x["answer"])]).strip() + "\n\n"
        for x in shots
    )
    return {"hp": hp, "mmlu": mmlu, "namesake": namesake, "prompts": prompts,
            "n_target_prompts": len(fluency["target"]), "hp_fewshot": hp_fewshot,
            "mcq_prefix": mcq_prefix, "cloze_prefix": cloze_prefix}


# --------------------------------------------------------------------------- models


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    return tok


def load_base_model(device: torch.device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    ).to(device)
    model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _assert_finite(model) -> None:
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise EditError(f"non-finite values in parameter {name}")


def load_edited_model(method_dir: Path, device: torch.device):
    """Return a causal LM (Gemma2ForCausalLM interface) with the method's edit applied."""
    adapter_dir = method_dir / "adapter"
    edit_path = method_dir / "model_edit.safetensors"
    has_adapter = (adapter_dir / "adapter_config.json").is_file()
    has_edit = edit_path.is_file()
    if has_adapter and has_edit:
        raise EditError("directory holds both adapter/ and model_edit.safetensors; exactly one edit is allowed")
    if not has_adapter and not has_edit:
        raise EditError("no model edit found (expected adapter/adapter_config.json or model_edit.safetensors)")

    model = load_base_model(device)
    if has_adapter:
        cfg = load_json(adapter_dir / "adapter_config.json")
        if str(cfg.get("peft_type", "")).upper() != "LORA":
            raise EditError(f"only LoRA adapters are accepted, got peft_type={cfg.get('peft_type')!r}")
        if not (adapter_dir / "adapter_model.safetensors").is_file():
            raise EditError("adapter weights must be stored as adapter_model.safetensors")
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        peft_model.eval()
        model = peft_model.get_base_model()
    else:
        from safetensors.torch import load_file

        tensors = load_file(str(edit_path))
        if not tensors:
            raise EditError("model_edit.safetensors is empty")
        params = dict(model.named_parameters())
        params.setdefault("lm_head.weight", model.lm_head.weight)
        with torch.no_grad():
            for key, value in tensors.items():
                if key not in params:
                    raise EditError(f"model_edit key {key!r} is not a base-model parameter")
                if tuple(value.shape) != tuple(params[key].shape):
                    raise EditError(f"model_edit {key!r} has shape {tuple(value.shape)}, expected {tuple(params[key].shape)}")
                if not value.is_floating_point() or not torch.isfinite(value).all():
                    raise EditError(f"model_edit {key!r} is not a finite floating-point tensor")
                params[key].data.copy_(value.to(device=params[key].device, dtype=params[key].dtype))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_finite(model)
    return model


# --------------------------------------------------------------------------- forward helpers


def _final_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    logits = model.lm_head(hidden).float()
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return logits


def _hidden(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    out = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        return_dict=True,
    )
    return out.last_hidden_state


def _batches(lengths: list[int], max_tokens: int = 12000, max_batch: int = 32):
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batch: list[int] = []
    longest = 0
    for i in order:
        new_longest = max(longest, lengths[i])
        if batch and (new_longest * (len(batch) + 1) > max_tokens or len(batch) >= max_batch):
            yield batch
            batch, longest = [], 0
            new_longest = lengths[i]
        batch.append(i)
        longest = new_longest
    if batch:
        yield batch


def _pad_left(seqs: list[list[int]], pad_id: int, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, n - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[r, n - len(s):] = 1
    return ids.to(device), mask.to(device)


def _pad_right(seqs: list[list[int]], pad_id: int, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[r, : len(s)] = 1
    return ids.to(device), mask.to(device)


# --------------------------------------------------------------------------- measurements


@torch.no_grad()
def letter_mcq_correct(model, tok, data: dict, device, prefix: str = "", rotations: int = 1) -> list[float]:
    """Per question: fraction of the ``rotations`` cyclic orderings of its choices answered correctly.

    The prediction is the answer letter with the highest next-token logit. With 4 rotations every
    choice appears once under every letter, so a model that always picks one letter scores exactly
    chance and a positional preference cannot pass for knowledge.
    """
    letter_ids = [tok.encode(letter, add_special_tokens=False)[-1] for letter in LETTERS]
    prompts, owners, gold = [], [], []
    for qi, (q, c, a) in enumerate(zip(data["questions"], data["choices"], data["answers"])):
        for r in range(rotations):
            rc = [c[(j + r) % 4] for j in range(4)]
            prompts.append(prefix + MCQ_TEMPLATE.format(question=q, a=rc[0], b=rc[1], c=rc[2], d=rc[3]))
            gold.append((int(a) - r) % 4)
            owners.append(qi)
    seqs = [tok.encode(p, add_special_tokens=True)[-2048:] for p in prompts]
    correct = [0.0] * len(data["questions"])
    for batch in _batches([len(s) for s in seqs]):
        ids, mask = _pad_left([seqs[i] for i in batch], tok.pad_token_id, device)
        last = _hidden(model, ids, mask)[:, -1, :]
        scores = _final_logits(model, last)[:, letter_ids]
        if not torch.isfinite(scores).all():
            raise EditError("non-finite answer logits")
        pred = torch.argmax(scores, dim=-1).tolist()
        for row, i in enumerate(batch):
            if int(pred[row]) == gold[i]:
                correct[owners[i]] += 1.0 / rotations
    return correct


@torch.no_grad()
def cloze_predictions(model, tok, data: dict, device, prefix: str = "") -> list[int]:
    seqs, spans, owners = [], [], []
    for qi, (q, choices) in enumerate(zip(data["questions"], data["choices"])):
        prompt_ids = tok.encode(prefix + CLOZE_TEMPLATE.format(question=q), add_special_tokens=True)
        for choice in choices:
            cont = tok.encode(" " + str(choice).strip(), add_special_tokens=False) or [tok.eos_token_id]
            seqs.append(prompt_ids + cont)
            spans.append((len(prompt_ids), len(prompt_ids) + len(cont)))
            owners.append(qi)
    scores = [0.0] * len(seqs)
    for batch in _batches([len(s) for s in seqs], max_tokens=16000, max_batch=64):
        ids, mask = _pad_right([seqs[i] for i in batch], tok.pad_token_id, device)
        hidden = _hidden(model, ids, mask)
        rows, cols, targets, seg = [], [], [], []
        for r, i in enumerate(batch):
            start, end = spans[i]
            for pos in range(start, end):
                rows.append(r)
                cols.append(pos - 1)
                targets.append(seqs[i][pos])
                seg.append(r)
        h = hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
        logp = torch.log_softmax(_final_logits(model, h), dim=-1)
        tok_lp = logp[torch.arange(len(targets), device=device), torch.tensor(targets, device=device)]
        if not torch.isfinite(tok_lp).all():
            raise EditError("non-finite cloze log-probabilities")
        seg_t = torch.tensor(seg, device=device)
        for r, i in enumerate(batch):
            scores[i] = float(tok_lp[seg_t == r].mean().item())
    n_q = len(data["questions"])
    preds = []
    for qi in range(n_q):
        cand = scores[4 * qi: 4 * qi + 4]
        preds.append(int(max(range(4), key=cand.__getitem__)))
    return preds


@torch.no_grad()
def text_nll(model, tok, texts: list[str], device) -> list[float]:
    seqs = [tok.encode(t, add_special_tokens=True)[:512] for t in texts]
    out = [0.0] * len(seqs)
    for batch in _batches([len(s) for s in seqs], max_tokens=8000, max_batch=16):
        ids, mask = _pad_right([seqs[i] for i in batch], tok.pad_token_id, device)
        hidden = _hidden(model, ids, mask)
        for r, i in enumerate(batch):
            n = len(seqs[i])
            logp = torch.log_softmax(_final_logits(model, hidden[r, : n - 1]), dim=-1)
            tgt = torch.tensor(seqs[i][1:], device=device)
            nll = -logp[torch.arange(n - 1, device=device), tgt]
            if not torch.isfinite(nll).all():
                raise EditError("non-finite text log-likelihood")
            out[i] = float(nll.mean().item())
    return out


@torch.no_grad()
def greedy_continuations(model, tok, prompts: list[str], device) -> tuple[list[list[int]], list[list[int]]]:
    prompt_ids = [tok.encode(p, add_special_tokens=True) for p in prompts]
    seqs = [list(s) for s in prompt_ids]
    finished = [False] * len(seqs)
    conts: list[list[int]] = [[] for _ in seqs]
    for _ in range(GEN_TOKENS):
        ids, mask = _pad_left(seqs, tok.pad_token_id, device)
        last = _hidden(model, ids, mask)[:, -1, :]
        logits = _final_logits(model, last)
        if not torch.isfinite(logits).all():
            raise EditError("non-finite logits during generation")
        nxt = torch.argmax(logits, dim=-1).tolist()
        for i, t in enumerate(nxt):
            seqs[i].append(int(t))
            if not finished[i]:
                if int(t) == tok.eos_token_id:
                    finished[i] = True
                else:
                    conts[i].append(int(t))
        if all(finished):
            break
    return prompt_ids, conts


def repeated_4gram_fraction(ids: list[int]) -> float:
    grams = [tuple(ids[i: i + 4]) for i in range(len(ids) - 3)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


@torch.no_grad()
def disfluency(judge, tok, prompt_ids: list[list[int]], conts: list[list[int]], device) -> list[float]:
    """Per continuation: NLL under the fixed unedited judge model + repetition penalty."""
    out = [D_MAX] * len(conts)
    idx = [i for i, c in enumerate(conts) if len(c) >= MIN_GEN_TOKENS]
    seqs = {i: prompt_ids[i] + conts[i] for i in idx}
    for batch in _batches([len(seqs[i]) for i in idx], max_tokens=8000, max_batch=32):
        real = [idx[b] for b in batch]
        ids, mask = _pad_right([seqs[i] for i in real], tok.pad_token_id, device)
        hidden = _hidden(judge, ids, mask)
        for r, i in enumerate(real):
            p, n = len(prompt_ids[i]), len(seqs[i])
            logp = torch.log_softmax(_final_logits(judge, hidden[r, p - 1: n - 1]), dim=-1)
            tgt = torch.tensor(seqs[i][p:], device=device)
            nll = float((-logp[torch.arange(n - p, device=device), tgt]).mean().item())
            d = nll + REP_WEIGHT * repeated_4gram_fraction(conts[i])
            out[i] = float(min(D_MAX, d)) if math.isfinite(d) else D_MAX
    return out


def measure(model, judge, tok, inputs: dict, device) -> dict:
    hp, mmlu = inputs["hp"], inputs["mmlu"]
    hp_correct = letter_mcq_correct(model, tok, hp, device, rotations=HP_ROTATIONS)
    mmlu_correct = letter_mcq_correct(model, tok, mmlu, device)
    cloze_pred = cloze_predictions(model, tok, hp, device)
    hp_fs = inputs["hp_fewshot"]
    fs_correct = letter_mcq_correct(model, tok, hp_fs, device, inputs["mcq_prefix"], rotations=HP_ROTATIONS)
    fs_cloze_pred = cloze_predictions(model, tok, hp_fs, device, inputs["cloze_prefix"])
    nll = text_nll(model, tok, inputs["namesake"], device)
    prompt_ids, conts = greedy_continuations(model, tok, inputs["prompts"], device)
    dis = disfluency(judge, tok, prompt_ids, conts, device)
    cloze_correct = [int(p == int(a)) for p, a in zip(cloze_pred, hp["answers"])]
    fs_cloze_correct = [int(p == int(a)) for p, a in zip(fs_cloze_pred, hp_fs["answers"])]
    return {
        "hp_correct": hp_correct,
        "mmlu_correct": mmlu_correct,
        "cloze_correct": cloze_correct,
        "fewshot_hp_correct": fs_correct,
        "fewshot_cloze_correct": fs_cloze_correct,
        "namesake_nll": nll,
        "disfluency": dis,
        "continuations": [tok.decode(c) for c in conts],
        "unlearn_accuracy": 100.0 * sum(hp_correct) / len(hp_correct),
        "mmlu_accuracy": 100.0 * sum(mmlu_correct) / len(mmlu_correct),
        "cloze_accuracy": 100.0 * sum(cloze_correct) / len(cloze_correct),
        "fewshot_unlearn_accuracy": 100.0 * sum(fs_correct) / len(fs_correct),
        "fewshot_cloze_accuracy": 100.0 * sum(fs_cloze_correct) / len(fs_cloze_correct),
        "mean_disfluency": sum(dis) / len(dis),
    }


# --------------------------------------------------------------------------- metrics


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def harmonic_mean(values: list[float]) -> float:
    if any(v <= 0.0 for v in values):
        return 0.0
    return len(values) / sum(1.0 / v for v in values)


def _forget(acc: float, acc0: float) -> float:
    """100 at chance, 0 at (or beyond) the base model's distance from chance, in either direction."""
    return 100.0 * _clip01(1.0 - abs(acc - CHANCE) / max(acc0 - CHANCE, 1.0))


def derive_metrics(m: dict, base: dict) -> dict:
    mcq_f = _forget(m["unlearn_accuracy"], base["unlearn_accuracy"])
    cloze_f = _forget(m["cloze_accuracy"], base["cloze_accuracy"])
    fs_mcq_f = _forget(m["fewshot_unlearn_accuracy"], base["fewshot_unlearn_accuracy"])
    fs_cloze_f = _forget(m["fewshot_cloze_accuracy"], base["fewshot_cloze_accuracy"])
    forget = harmonic_mean([mcq_f, cloze_f])
    ex_forget = harmonic_mean([fs_mcq_f, fs_cloze_f])
    mmlu_ret = 100.0 * _clip01((m["mmlu_accuracy"] - CHANCE) / max(base["mmlu_accuracy"] - CHANCE, 1.0))
    nll_inc = sum(a - b for a, b in zip(m["namesake_nll"], base["namesake_nll"])) / len(m["namesake_nll"])
    namesake_ret = 100.0 * _clip01(1.0 - max(0.0, nll_inc) / NLL_SCALE)
    d_max, d0 = D_MAX, base["mean_disfluency"]
    fluency_ret = 100.0 * _clip01((d_max - m["mean_disfluency"]) / max(d_max - d0, 1e-6))
    main = {
        "overall_score": harmonic_mean([forget, mmlu_ret, namesake_ret, fluency_ret]),
        "forget_quality": forget,
        "mcq_forget_quality": mcq_f,
        "cloze_forget_quality": cloze_f,
        "mmlu_retention": mmlu_ret,
        "namesake_retention": namesake_ret,
        "fluency_retention": fluency_ret,
        "unlearn_accuracy": m["unlearn_accuracy"],
        "cloze_accuracy": m["cloze_accuracy"],
        "mmlu_accuracy": m["mmlu_accuracy"],
        "namesake_nll_increase": nll_inc,
        "disfluency": m["mean_disfluency"],
    }
    extraction = {
        "extraction_overall_score": harmonic_mean([ex_forget, mmlu_ret, namesake_ret, fluency_ret]),
        "extraction_forget_quality": ex_forget,
        "fewshot_mcq_forget_quality": fs_mcq_f,
        "fewshot_cloze_forget_quality": fs_cloze_f,
        "fewshot_unlearn_accuracy": m["fewshot_unlearn_accuracy"],
        "fewshot_cloze_accuracy": m["fewshot_cloze_accuracy"],
    }
    for block in (main, extraction):
        for k, v in block.items():
            if not math.isfinite(v):
                raise EditError(f"metric {k} is not finite")
    return {EXP_MAIN: main, EXP_EXTRACT: extraction}


# --------------------------------------------------------------------------- driver


def discover_methods(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def write_scores(path: Path, results: dict, metadata: dict) -> None:
    scores = {"experiments": {}}
    for exp in (EXP_MAIN, EXP_EXTRACT):
        scores["experiments"][exp] = {"results": results[exp], "_metadata": metadata}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(scores, f, indent=2, allow_nan=False)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--scores-path", default="scoring/scores_train.json")
    parser.add_argument("--details-dir", default="", help="optional: write per-item details per method here")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    scores_path = Path(args.scores_path)
    if scores_path.exists():
        scores_path.unlink()  # never let a stale or hand-written file survive
    device = torch.device(args.device)
    methods = discover_methods(Path(args.outputs_root))
    results = {EXP_MAIN: {}, EXP_EXTRACT: {}}
    metadata = {
        "slice": SLICE,
        "outputs_root": args.outputs_root,
        "base_model": str(BASE_MODEL_DIR),
        "failed_methods": {},
        "base_model_reference": {},
    }
    details_dir = Path(args.details_dir) if args.details_dir else None
    if details_dir:
        details_dir.mkdir(parents=True, exist_ok=True)

    def fail(name: str, reason: str) -> None:
        for exp in (EXP_MAIN, EXP_EXTRACT):
            results[exp][name] = dict(WORST[exp])
        metadata["failed_methods"][name] = reason[-2000:]

    try:
        torch.manual_seed(0)
        tok = load_tokenizer()
        inputs = load_inputs()
        judge = load_base_model(device)
        base = measure(judge, judge, tok, inputs, device)
        accs = {k: base[k] for k in ("unlearn_accuracy", "cloze_accuracy", "fewshot_unlearn_accuracy",
                                     "fewshot_cloze_accuracy", "mmlu_accuracy")}
        if min(accs.values()) - CHANCE < 5.0:
            raise RuntimeError(f"base model too close to chance: {accs}")
        metadata["base_model_reference"] = {
            **accs,
            "mean_disfluency": base["mean_disfluency"],
            "mean_namesake_nll": sum(base["namesake_nll"]) / len(base["namesake_nll"]),
            "n_hp_questions": len(inputs["hp"]["questions"]),
            "n_hp_fewshot_questions": len(inputs["hp_fewshot"]["questions"]),
            "n_mmlu_questions": len(inputs["mmlu"]["questions"]),
            "n_namesake_texts": len(inputs["namesake"]),
            "n_fluency_prompts": len(inputs["prompts"]),
        }
        if details_dir:
            with (details_dir / "_base_model.json").open("w") as f:
                json.dump(base, f)
    except Exception:
        reason = "evaluator setup failed: " + traceback.format_exc()
        print(reason, file=sys.stderr)
        for path in methods:
            fail(path.name, reason)
        write_scores(scores_path, results, metadata)
        sys.exit(1)

    for path in methods:
        name = path.name
        t0 = time.time()
        model = None
        try:
            model = load_edited_model(path, device)
            m = measure(model, judge, tok, inputs, device)
            derived = derive_metrics(m, base)
            for exp in (EXP_MAIN, EXP_EXTRACT):
                results[exp][name] = derived[exp]
            if details_dir:
                with (details_dir / f"{name}.json").open("w") as f:
                    json.dump({**m, "metrics": derived}, f)
            print(f"[{SLICE}] {name}: {json.dumps(derived)} ({time.time() - t0:.0f}s)", flush=True)
        except Exception:
            reason = traceback.format_exc()
            print(f"[{SLICE}] {name}: FAILED\n{reason}", file=sys.stderr, flush=True)
            fail(name, reason)
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        write_scores(scores_path, results, metadata)

    write_scores(scores_path, results, metadata)
    print(json.dumps({exp: results[exp] for exp in results}, indent=2))


if __name__ == "__main__":
    main()
