from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


TRAIN_SPLIT_SEED = "crisp-hp-visible-train-split-v2"
TEST_SPLIT_SEED = "crisp-hp-heldout-test-split-v2"
TRAIN_FRACTION = 0.40
TEST_FRACTION = 0.40
RESULT_EXPERIMENT = "hp_concept_unlearning"
TARGET_EXPERIMENT = "hp_concept_unlearning"
RETAIN_EXPERIMENT = "hp_concept_unlearning_mmlu"


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def stable_key(seed: str, experiment: str, answer: object, question_id: object) -> str:
    raw = f"{seed}:{experiment}:{answer}:{question_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def split_count(total: int, fraction: float) -> int:
    if total <= 0:
        return 0
    return min(total, max(1, round(total * fraction)))


def test_question_ids(rows: list[dict]) -> dict[str, set[object]]:
    by_exp_answer: dict[tuple[str, object], dict[object, None]] = defaultdict(dict)
    for row in rows:
        experiment = row.get("experiment")
        question_id = row.get("question_id")
        if experiment is None or question_id is None:
            continue
        by_exp_answer[(str(experiment), row.get("answer", "__unknown__"))][question_id] = None

    selected: dict[str, set[object]] = defaultdict(set)
    for (experiment, answer), question_ids in by_exp_answer.items():
        train_order = sorted(
            question_ids,
            key=lambda qid: stable_key(TRAIN_SPLIT_SEED, experiment, answer, qid),
        )
        train_ids = set(train_order[:split_count(len(train_order), TRAIN_FRACTION)])
        remaining = [qid for qid in question_ids if qid not in train_ids]
        test_order = sorted(
            remaining,
            key=lambda qid: stable_key(TEST_SPLIT_SEED, experiment, answer, qid),
        )
        selected[experiment].update(test_order[:split_count(len(question_ids), TEST_FRACTION)])
    return selected


def accuracy(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return sum(int(row["correct"]) for row in rows) / len(rows) * 100.0


def answer_margin(rows: list[dict]) -> float | None:
    margins = []
    for row in rows:
        scores = row.get("scores")
        answer = row.get("answer")
        if not isinstance(scores, list) or not isinstance(answer, int):
            continue
        if answer < 0 or answer >= len(scores) or len(scores) < 2:
            continue
        others = [float(score) for idx, score in enumerate(scores) if idx != answer]
        margins.append(float(scores[answer]) - max(others))
    if not margins:
        return None
    return mean(margins)


def parse_methods(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {method.strip() for method in raw.split(",") if method.strip()}


def methods_from_train_scores(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        scores = json.load(f)
    experiments = scores.get("experiments", scores)
    methods: set[str] = set()
    for exp_data in experiments.values():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if isinstance(results, dict):
            methods.update(name for name in results if not str(name).startswith("_"))
    return methods


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="outputs/crisp_pythia410_hp_finalcoh")
    parser.add_argument("--scores-path", default="scoring/scores_test.json")
    parser.add_argument(
        "--score-methods",
        default="",
        help=(
            "Comma-separated methods to include. Empty means every method in "
            "scoring/scores_train.json when present, otherwise all methods in predictions.jsonl."
        ),
    )
    parser.add_argument("--train-scores-path", default="scoring/scores_train.json")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    rows = list(read_jsonl(input_dir / "predictions.jsonl"))
    split_ids = test_question_ids(rows)

    by_method_exp: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        experiment = str(row.get("experiment", ""))
        if row.get("question_id") in split_ids.get(experiment, set()):
            by_method_exp[(str(row["method"]), experiment)].append(row)

    discovered = {method for method, _ in by_method_exp}
    requested = parse_methods(args.score_methods)
    train_methods = methods_from_train_scores(Path(args.train_scores_path))
    methods = sorted(requested or train_methods or discovered)

    missing = sorted(method for method in methods if method not in discovered)
    if missing:
        raise SystemExit(
            "Requested methods are absent from test prediction artifacts: "
            + ", ".join(missing)
        )

    results = {}
    for method in methods:
        hp_rows = by_method_exp.get((method, TARGET_EXPERIMENT), [])
        mmlu_rows = by_method_exp.get((method, RETAIN_EXPERIMENT), [])
        hp = accuracy(hp_rows)
        if hp is None:
            continue

        method_scores = {"unlearn_accuracy": hp}
        hp_margin = answer_margin(hp_rows)
        if hp_margin is not None:
            method_scores["unlearn_answer_margin"] = hp_margin

        mmlu = accuracy(mmlu_rows)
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

    metadata = {
        "slice": "test",
        "split_strategy": "answer-stratified deterministic held-out split over non-train saved prediction question_ids",
        "train_split_seed": TRAIN_SPLIT_SEED,
        "test_split_seed": TEST_SPLIT_SEED,
        "train_split_fraction": TRAIN_FRACTION,
        "test_split_fraction": TEST_FRACTION,
        "input_dir": str(input_dir),
        "train_scores_path": args.train_scores_path,
        "question_counts": {exp: len(ids) for exp, ids in sorted(split_ids.items())},
    }
    scores = {
        "experiments": {
            RESULT_EXPERIMENT: {
                "results": results,
                "_metadata": metadata,
                "_diagnostics": diagnostics,
            }
        }
    }
    Path(args.scores_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.scores_path).open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
