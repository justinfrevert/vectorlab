"""Offline acceptance tests for custom data, reusable bundles and the public CLI."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from experiments import lab, workbench
from experiments.config import DEFAULT_CONFIG, load_config
from experiments.data import labeled_rows, make_split, parse_csv, read_csv
from vectorlab import Classifier, cli

SAMPLES = Path(__file__).resolve().parents[1] / "examples"


def dataset(counts):
    return labeled_rows(
        (f"example category{i} message{j}", f"topic {i}")
        for i, count in enumerate(counts)
        for j in range(count)
    )


def test_csv_quoting_bom_unicode_and_duplicate_handling():
    data = parse_csv(
        '\ufeffid,label,text\r\n1,b,"line, 1\nété"\r\n2,b,"LINE, 1  été"\r\n3,A,猫\r\n'
    )
    assert data.texts.tolist() == ["line, 1\nété", "猫"]
    assert data.names == ("A", "b")
    assert data.labels.tolist() == [1, 0]
    assert data.id == parse_csv('text,label\n"line, 1\nété",b\n猫,A').id


@pytest.mark.parametrize(
    "csv,reason",
    [
        ("", "text,label"),
        ("text,text,label\nhello,a,b", "text,label"),
        ("label,text\n", "at least one"),
        ("text,label\nhi,one\nHI,two", "Conflicting"),
        ("text,label\nhello,  ", "nonempty"),
        ("text,label\n ,tag", "nonempty"),
        ("text,label\na,b,c", "columns"),
        ('text,label\n"bad,quote', "Invalid CSV"),
    ],
)
def test_malformed_csv(csv, reason):
    with pytest.raises(ValueError, match=reason):
        parse_csv(csv)


@pytest.mark.parametrize("counts", [[2, 2], [2, 4, 82], [6] * 3, [12] * 5, [40] * 17])
def test_custom_split_is_stable_across_seeds_and_preserves_rare_classes(counts):
    data = dataset(counts)
    config = data.settings(load_config(DEFAULT_CONFIG))
    split = make_split(data.labels, config, data.names)
    assert not set(split.train) & set(split.validation)
    assert len(split.validation) == config.validation_size
    assert not len(split.test)
    assert np.all(np.bincount(data.labels[split.train]) == config.examples_per_class)
    assert set(data.labels[split.validation]) == set(range(len(counts)))
    assert ("tuned" in config.models) == (config.examples_per_class >= 5)
    changed = make_split(data.labels, replace(config, seed=42), data.names)
    np.testing.assert_array_equal(split.validation, changed.validation)


def test_invalid_inputs_and_knn_limit_use_actual_training_counts():
    with pytest.raises(ValueError, match="at least two"):
        Classifier.fit(["one", "two"], ["a", "a"], model="tfidf")
    with pytest.raises(ValueError, match="shorter"):
        Classifier.fit(["one", "two"], ["a"], model="tfidf")
    with pytest.raises(ValueError, match="5 distinct"):
        Classifier.fit_dataset(dataset([4, 12]), model="tuned")
    with pytest.raises(ValueError, match="2 distinct"):
        dataset([1, 12]).settings(load_config(DEFAULT_CONFIG))
    with pytest.raises(ValueError, match="neighbors"):
        Classifier.fit_dataset(dataset([2, 2]), model="tfidf", classifier="knn")
    # Five labels can have five neighbors with a single training example each.
    Classifier.fit_dataset(dataset([1] * 5), model="tfidf", classifier="knn")


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), True, "1"])
def test_invalid_review_cutoff(threshold):
    with pytest.raises(ValueError, match="threshold"):
        Classifier.fit_dataset(dataset([2, 2]), model="tfidf", threshold=threshold)


def test_review_is_separate_from_top_label_and_can_be_overridden():
    model = Classifier.fit(["alpha", "bravo"], ["a", "b"], model="tfidf", threshold=0.7)
    decision = model.predict("other")
    assert decision == {"label": None, "suggestion": "a", "score": 0.5, "review": True}
    assert model.predict("other", threshold=0.5)["label"] == "a"
    assert model.predict_many([]) == []
    with pytest.raises(ValueError, match="nonempty"):
        model.predict("  ")
    test = parse_csv("text,label\nalpha one,a\nbravo two,b\nother,unknown")
    with pytest.raises(ValueError, match="Unrecognized"):
        model.evaluate(test)
    with pytest.raises(ValueError, match="different"):
        model.evaluate(test, unknown_label="b")
    metrics = model.evaluate(test, unknown_label="unknown", threshold=0.55)
    assert metrics["supported"] == 2 and metrics["unsupported"] == 1
    assert metrics["accepted_accuracy"] == metrics["accuracy"] == 1
    assert metrics["coverage"] == pytest.approx(2 / 3)
    assert metrics["unsupported_acceptance_rate"] == 0
    assert model.evaluate(test, unknown_label="unknown", threshold=0)["unsupported_accepted"] == 1
    assert model.evaluate(test, unknown_label="unknown", threshold=1)["accepted_accuracy"] is None


@pytest.fixture
def local_encoder(tmp_path, monkeypatch):
    """A real tiny BERT and tokenizer exercise safetensors without network access."""
    torch.set_num_threads(1)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nexample\ncategory0\ncategory1\ncategory2\n"
    )
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    tiny = BertModel(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
        )
    )

    def local(loader, **kwargs):
        return tokenizer if loader == workbench.AutoTokenizer else tiny

    monkeypatch.setattr(workbench, "load_pretrained", local)


@pytest.mark.parametrize("model", ["tfidf", "frozen", "tuned"])
@pytest.mark.parametrize("head", ["knn", "logistic"])
def test_offline_roundtrip_and_resave(tmp_path, local_encoder, model, head):
    data = dataset([5, 5, 5])
    clf = Classifier.fit_dataset(data, model=model, classifier=head, threshold=0.75)
    expected = clf.predict_many(data.texts)
    path = clf.save(tmp_path / "bundle")
    assert not list(path.rglob("*.pkl"))
    assert not list(path.rglob("*.bin"))
    with pytest.raises(FileExistsError):
        clf.save(path)
    restored = Classifier.load(path)
    cloned = Classifier.load(restored.save(tmp_path / "copy"))
    assert cloned.labels == data.names
    assert cloned.threshold == clf.threshold
    for actual, original in zip(cloned.predict_many(data.texts), expected, strict=True):
        assert actual["score"] == pytest.approx(original["score"])
        assert actual["label"] == original["label"]
        assert actual["suggestion"] == original["suggestion"]


@pytest.mark.parametrize("head", ["logistic", "knn"])
def test_interactive_export_preserves_review_and_predictions(tmp_path, head):
    data = dataset([8, 10])
    # Use both classes in every vote. A unanimous KNN score of 1 passes a cutoff of 1.
    config = data.settings(
        load_config(DEFAULT_CONFIG, models=["tfidf"], classifier=head, threshold=1, neighbors=12)
    )
    session = lab.train(config, lambda *args: None, dataset=data, output_dir=tmp_path)
    assert session.result["labels"] == list(data.names)
    assert session.result["metrics"]["tfidf"]["reviewed"] > 0
    run = tmp_path / session.result["run_id"]
    assert lab.history(tmp_path)[0]["dataset"] == data.title
    assert json.loads((run / "splits.json").read_text())["data_revision"] == data.id
    restored = Classifier.load(session.export("tfidf", tmp_path / "model"))
    original = session.predict("category1")["tfidf"]
    predicted = restored.predict("category1")
    assert predicted["suggestion"] == data.names[original["predicted"]]
    assert predicted["score"] == pytest.approx(max(original["scores"]), abs=1e-6)
    assert predicted["review"] == original["review"]
    with pytest.raises(ValueError, match="original CSV"):
        workbench.run(config, tmp_path, dataset([7, 10]))


def test_cli_in_empty_directory(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["vectorlab", *args])
        cli.main()
        return json.loads(capsys.readouterr().out)

    training = str(SAMPLES / "issues.csv")
    test = str(SAMPLES / "issues-test.csv")
    result = run("train", "--data", training, "--output", "model", "--model", "tfidf")
    assert result["examples"] == 36
    assert result["labels"] == ["bug", "feature", "question"]
    prediction = run("predict", "--model", "model", "--threshold", "1", "A question")
    assert prediction["review"] and prediction["label"] is None
    report = run("evaluate", "--model", "model", "--data", test, "--unknown-label", "other")
    assert report["supported"] == 18 and report["unsupported_accepted"] == 6
    monkeypatch.setattr(sys, "argv", ["experiment", "--data", training, "--models", "tfidf"])
    workbench.main()
    path = next(Path("runs").iterdir())
    config = load_config(path / "config.json")
    assert config.dataset_id == read_csv(training).id
    replay = workbench.run(config, tmp_path, read_csv(training))
    assert (path / "predictions.csv").read_bytes() == (replay / "predictions.csv").read_bytes()


def test_single_character_corpus_has_reusable_features(tmp_path):
    model = Classifier.fit(
        ["A", "B", "+", "-"], ["letter", "letter", "symbol", "symbol"], model="tfidf"
    )
    restored = Classifier.load(model.save(tmp_path / "short"))
    assert restored.predict("+")["label"] == "symbol"
    assert restored.predict("A")["label"] == "letter"
