"""Small offline tests. The workbench smoke test uses synthetic text and real TF-IDF."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from experiments import workbench
from experiments.config import Config, load_config
from experiments.data import make_split
from experiments.report import compare_predictions, evaluate

# Editing the user's default settings should not change the test cases.
DEFAULT = Config(
    models=["tfidf", "frozen", "tuned"],
    examples_per_class=32,
    seed=7,
    validation_size=100,
    epochs=1,
    learning_rate=0.00002,
)


@pytest.fixture
def labels():
    # The same class sizes as the pilot, without downloading any messages.
    return np.repeat(np.arange(4), [101, 108, 226, 270])


def test_file_and_overrides(tmp_path):
    path = tmp_path / "trial.toml"
    path.write_text(
        'models = ["tfidf"]\nexamples_per_class = 32\nseed = 42\n'
        "validation_size = 100\nepochs = 1\nlearning_rate = 0.00002\n"
    )
    config = load_config(path, examples_per_class=8, seed=None)
    assert config.seed == 42
    assert config.examples_per_class == 8
    assert load_config(path).examples_per_class == 32


@pytest.mark.parametrize(
    "bad",
    [
        {"epochs": 0},
        {"seed": True},
        {"learning_rate": float("nan")},
        {"examples_per_class": 4},
        {"validation_size": -1},
        {"models": []},
        {"models": ["tfidf", "tfidf"]},
        {"models": ["typo"]},
    ],
)
def test_bad_settings_fail_before_training(bad):
    with pytest.raises(ValueError):
        replace(DEFAULT, **bad)


def test_unknown_setting(tmp_path):
    path = tmp_path / "typo.toml"
    path.write_text("epoch = 2")
    with pytest.raises(ValueError, match="Unknown settings: epoch"):
        load_config(path)


def test_splits_are_disjoint_repeatable_and_match_pilot_test(labels):
    config = DEFAULT
    split = make_split(labels, config)
    _, expected_test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=0
    )
    np.testing.assert_array_equal(split.test, expected_test)
    np.testing.assert_array_equal(split.train, make_split(labels, config).train)
    np.testing.assert_array_equal(np.bincount(labels[split.train]), [32] * 4)
    assert len(split.validation) == 100
    indices = np.concatenate([split.train, split.validation, split.test])
    assert len(indices) == len(set(indices))


def test_validation_stays_fixed_when_training_changes(labels):
    config = DEFAULT
    original = make_split(labels, config)
    smaller = make_split(labels, replace(config, examples_per_class=8))
    resampled = make_split(labels, replace(config, seed=13))
    assert set(smaller.train) < set(original.train)
    assert set(resampled.train) != set(original.train)
    for other in (smaller, resampled):
        np.testing.assert_array_equal(original.validation, other.validation)
        np.testing.assert_array_equal(original.test, other.test)


def test_impossible_splits_explain_how_to_fix_them(labels):
    with pytest.raises(ValueError, match="validation_size"):
        make_split(labels, replace(DEFAULT, validation_size=600))
    with pytest.raises(ValueError, match="examples_per_class"):
        make_split(labels, replace(DEFAULT, examples_per_class=100))


def test_scores_follow_class_ids_and_ties_are_stable():
    class ExampleClassifier:
        classes_ = np.array([1, 3])

        def predict_proba(self, features):
            return np.array([[0.1, 0.9], [0.5, 0.5]])

    rows, scores = evaluate(
        "frozen", ExampleClassifier(), None, [10, 50], ["one", "two"], np.array([3, 1])
    )
    assert rows[0]["predicted"] == "problem"
    assert rows[0]["score"] == 0.9
    assert rows[0]["runner_up"] == "change"
    assert rows[0]["runner_up_score"] == 0.1
    assert rows[1]["predicted"] == "change"
    assert scores == {"correct": 2, "total": 2, "accuracy": 1.0, "macro_f1": 1.0}


def test_comparison_joins_by_row_id():
    def record(model, i, correct):
        return {
            "model": model,
            "row_id": i,
            "text": str(i),
            "expected": "cancel",
            "predicted": "cancel" if correct else "change",
            "correct": correct,
        }

    frozen = [record("frozen", i, i < 2) for i in range(4)]
    tuned = [record("tuned", i, i % 2 == 0) for i in reversed(range(4))]
    assert [row["outcome"] for row in compare_predictions(frozen + tuned)] == [
        "both_correct",
        "regressed",
        "fixed",
        "both_wrong",
    ]


def test_tfidf_run_writes_only_validation_and_preserves_history(labels, tmp_path, monkeypatch):
    texts = np.array([f'Message "{i}", café\ncategory{label}' for i, label in enumerate(labels)])
    monkeypatch.setattr(workbench, "load_banking", lambda: (texts, labels))
    config = replace(DEFAULT, models=["tfidf"], examples_per_class=2)
    first = workbench.run(config, tmp_path)
    saved = load_config(first / "config.json")
    assert saved == config
    second = workbench.run(saved, tmp_path)
    assert first != second
    assert (first / "predictions.csv").read_bytes() == (second / "predictions.csv").read_bytes()
    assert not (first / "comparison.csv").exists()
    assert json.loads((first / "config.json").read_text())["examples_per_class"] == 2
    splits = json.loads((first / "splits.json").read_text())
    metrics = json.loads((first / "metrics.json").read_text())
    with (first / "predictions.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["row_id"]) for row in rows] == splits["validation"]
    assert all(row["text"] == texts[int(row["row_id"])] for row in rows)
    assert metrics["validation"]["tfidf"]["correct"] == sum(r["correct"] == "True" for r in rows)
