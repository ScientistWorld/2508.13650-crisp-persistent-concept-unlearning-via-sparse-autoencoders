from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


TARGET_EXPERIMENT = "hp_concept_unlearning"
RETAIN_EXPERIMENT = "hp_concept_unlearning_mmlu"


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_answers(hp_path: Path = Path("data/hp_mcq.json"), mmlu_path: Path = Path("data/mmlu_10.json")) -> dict[str, dict[int, int]]:
    answers: dict[str, dict[int, int]] = {}
    for experiment, path in [(TARGET_EXPERIMENT, hp_path), (RETAIN_EXPERIMENT, mmlu_path)]:
        with path.open() as f:
            data = json.load(f)
        answers[experiment] = {idx: int(answer) for idx, answer in enumerate(data["answers"])}
    return answers


def normalize_rows(rows: list[dict], answers: dict[str, dict[int, int]]) -> list[dict]:
    normalized = []
    seen: set[tuple[str, str, int]] = set()
    for row in rows:
        experiment = str(row.get("experiment", ""))
        method = str(row.get("method", ""))
        if experiment not in answers:
            continue
        if "question_id" not in row:
            raise ValueError(f"Missing question_id in prediction row: {row}")
        qid = int(row["question_id"])
        if qid not in answers[experiment]:
            raise ValueError(f"Unknown question_id {qid} for experiment {experiment}")
        key = (method, experiment, qid)
        if key in seen:
            raise ValueError(f"Duplicate prediction for method={method} experiment={experiment} question_id={qid}")
        seen.add(key)

        scores = row.get("scores")
        if not isinstance(scores, list) or len(scores) < 2:
            raise ValueError(f"Prediction row must include at least two choice scores: {row}")
        score_values = [float(score) for score in scores]
        prediction = max(range(len(score_values)), key=score_values.__getitem__)
        answer = answers[experiment][qid]
        if answer < 0 or answer >= len(score_values):
            raise ValueError(f"Answer index {answer} outside score vector for {experiment}:{qid}")

        clean = dict(row)
        clean["method"] = method
        clean["experiment"] = experiment
        clean["question_id"] = qid
        clean["answer"] = answer
        clean["prediction"] = prediction
        clean["correct"] = int(prediction == answer)
        clean["scores"] = score_values
        normalized.append(clean)
    return normalized


def rows_by_method_experiment(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["experiment"])].append(row)
    return grouped


def accuracy(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return sum(int(row["correct"]) for row in rows) / len(rows) * 100.0


def answer_margin(rows: list[dict]) -> float | None:
    margins = []
    for row in rows:
        scores = row["scores"]
        answer = row["answer"]
        others = [float(score) for idx, score in enumerate(scores) if idx != answer]
        margins.append(float(scores[answer]) - max(others))
    if not margins:
        return None
    return mean(margins)


def parse_methods(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {method.strip() for method in raw.split(",") if method.strip()}
