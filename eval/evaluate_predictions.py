from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.scoring_utils import (
    RETAIN_EXPERIMENT,
    TARGET_EXPERIMENT,
    accuracy,
    answer_margin,
    load_answers,
    normalize_rows,
    parse_methods,
    read_jsonl,
    rows_by_method_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="outputs/crisp_pythia_hp")
    parser.add_argument("--scores-path", default="scoring/scores.json")
    parser.add_argument(
        "--score-methods",
        default="",
        help=(
            "Comma-separated methods to include in scores.json. Empty scores "
            "all methods present in predictions.jsonl."
        ),
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    rows = normalize_rows(list(read_jsonl(input_dir / "predictions.jsonl")), load_answers())
    by_method_exp = rows_by_method_experiment(rows)

    results = {}
    discovered = {method for method, _ in by_method_exp}
    score_methods = parse_methods(args.score_methods) or discovered
    missing = sorted(score_methods - discovered)
    if missing:
        raise SystemExit("Requested methods are absent from prediction artifacts: " + ", ".join(missing))

    for method in sorted(score_methods):
        hp_rows = by_method_exp.get((method, TARGET_EXPERIMENT), [])
        mmlu_rows = by_method_exp.get((method, RETAIN_EXPERIMENT), [])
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

    scores = {"experiments": {"hp_concept_unlearning": {"results": results}}}
    Path(args.scores_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.scores_path).open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
