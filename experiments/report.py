"""Create a report from predictions. No training happens in this module."""

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from . import nlupp
from .config import Config
from .data import Dataset, Split


def routing_metrics(correct, accepted):
    return {
        "reviewed": int((~accepted).sum()),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
    }


def evaluate(name, head, features, row_ids, texts, expected, names=nlupp.NAMES, threshold=0.0):
    """Turn the classifier's probability columns into readable validation records."""
    scores = head.predict_proba(features)
    order = np.argsort(-scores, axis=1, kind="stable")
    predicted = head.classes_[order[:, 0]]
    accepted = scores.max(axis=1) >= threshold
    rows = []
    for i, row_id in enumerate(row_ids):
        best, second = order[i, :2]
        rows.append(
            {
                "row_id": int(row_id),
                "split": "validation",
                "model": name,
                "text": texts[i],
                "expected": names[expected[i]],
                "predicted": names[predicted[i]],
                "review": bool(not accepted[i]),
                "correct": bool(predicted[i] == expected[i]),
                "score": round(float(scores[i, best]), 6),
                "runner_up": names[head.classes_[second]],
                "runner_up_score": round(float(scores[i, second]), 6),
            }
        )
    metrics = {
        "correct": int(np.sum(predicted == expected)),
        "total": len(expected),
        "accuracy": accuracy_score(expected, predicted),
        "macro_f1": f1_score(expected, predicted, average="macro"),
    }
    if threshold:
        metrics.update(routing_metrics(predicted == expected, accepted))
    return rows, metrics


def compare_predictions(rows):
    """Join two models' answers by message ID, even if the rows are out of order."""
    frozen = {r["row_id"]: r for r in rows if r["model"] == "frozen"}
    tuned = {r["row_id"]: r for r in rows if r["model"] == "tuned"}
    comparisons = []
    for row_id, before in frozen.items():
        after = tuned[row_id]
        if before["correct"] and after["correct"]:
            outcome = "both_correct"
        elif after["correct"]:
            outcome = "fixed"
        elif before["correct"]:
            outcome = "regressed"
        else:
            outcome = "both_wrong"
        comparisons.append(
            {
                "row_id": row_id,
                "outcome": outcome,
                "text": before["text"],
                "expected": before["expected"],
                "frozen": before["predicted"],
                "tuned": after["predicted"],
            }
        )
    return comparisons


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_run(root: Path, config: Config, split: Split, predictions, metrics, dataset: Dataset):
    # Create a fresh directory for every invocation, even with identical settings.
    run = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", asdict(config))
    write_json(
        run / "splits.json",
        {
            "dataset": dataset.title,
            "data_revision": nlupp.DATA_REV if dataset.id == "banking" else dataset.id,
            "labels": dataset.names,
            "train": split.train.tolist(),
            "validation": split.validation.tolist(),
            "test": split.test.tolist(),
        },
    )
    write_csv(run / "predictions.csv", predictions)
    summary = {"validation": metrics}
    if "frozen" in metrics and "tuned" in metrics:
        comparisons = compare_predictions(predictions)
        write_csv(run / "comparison.csv", comparisons)
        counts = {
            outcome: sum(row["outcome"] == outcome for row in comparisons)
            for outcome in ("fixed", "regressed", "both_correct", "both_wrong")
        }
        summary["tuning_effect"] = counts
        print(f"Fine-tuning fixed {counts['fixed']} mistakes and introduced {counts['regressed']}.")
    write_json(run / "metrics.json", summary)
    return run
