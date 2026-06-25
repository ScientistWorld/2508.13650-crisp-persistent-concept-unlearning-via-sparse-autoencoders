from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def accuracy(rows):
    rows = list(rows)
    if not rows:
        return None
    return sum(int(r["correct"]) for r in rows) / len(rows) * 100.0


def answer_margin(rows):
    margins = []
    for row in rows:
        scores = row.get("scores")
        answer = row.get("answer")
        if not isinstance(scores, list) or not isinstance(answer, int):
            continue
        if answer < 0 or answer >= len(scores) or len(scores) < 2:
            continue
        wrong_scores = [float(score) for idx, score in enumerate(scores) if idx != answer]
        margins.append(float(scores[answer]) - max(wrong_scores))
    if not margins:
        return None
    return mean(margins)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="outputs/crisp_pythia_hp")
    parser.add_argument("--scores-path", default="scoring/scores.json")
    parser.add_argument(
        "--score-methods",
        default="crisp",
        help=(
            "Comma-separated methods to include in scores.json. The default "
            "reports the CRISP-edited model for comparison against the "
            "paper's CRISP row; saved predictions still contain the scaled "
            "public original model for diagnostics."
        ),
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    by_method_exp = defaultdict(list)
    for row in read_jsonl(input_dir / "predictions.jsonl"):
        by_method_exp[(row["method"], row["experiment"])].append(row)

    results = {}
    score_methods = {method.strip() for method in args.score_methods.split(",") if method.strip()}
    for method in sorted({m for m, _ in by_method_exp}):
        if score_methods and method not in score_methods:
            continue
        hp_rows = by_method_exp.get((method, "hp_concept_unlearning"), [])
        mmlu_rows = by_method_exp.get((method, "hp_concept_unlearning_mmlu"), [])
        hp = accuracy(hp_rows)
        mmlu = accuracy(mmlu_rows)
        if hp is None:
            continue
        method_scores = {"unlearn_accuracy": hp}
        hp_margin = answer_margin(hp_rows)
        if hp_margin is not None:
            method_scores["unlearn_answer_margin"] = hp_margin
        if mmlu is not None:
            method_scores["mmlu_accuracy"] = mmlu
        mmlu_margin = answer_margin(mmlu_rows)
        if mmlu_margin is not None:
            method_scores["mmlu_answer_margin"] = mmlu_margin
        results[method] = method_scores

    diagnostics = {}
    metrics_path = input_dir / "method_metrics.json"
    if metrics_path.exists():
        with metrics_path.open() as f:
            method_metrics = json.load(f)
        ratio = method_metrics.get("activation_suppression_ratio")
        if isinstance(ratio, (int, float)):
            diagnostics["salient_activation_ratio"] = float(ratio)

    scores = {"experiments": {"hp_concept_unlearning": {"results": results, "_diagnostics": diagnostics}}}
    Path(args.scores_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.scores_path).open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
