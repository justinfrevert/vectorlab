"""Offline checks for the local website, using synthetic messages and a tiny encoder."""

import json
import threading
import time
from dataclasses import replace
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch

from experiments import lab, nlupp, server, workbench
from experiments.config import Config

BASE = Config(["tfidf"], 6, 7, 40, 1, 0.00002)


@pytest.fixture
def messages(monkeypatch):
    labels = np.repeat(np.arange(4), 50)
    texts = np.array([f"message {i} intent{label}" for i, label in enumerate(labels)])
    monkeypatch.setattr(lab, "load_banking", lambda _: (texts, labels))
    return texts


@pytest.mark.parametrize("classifier", ["logistic", "knn"])
def test_session_uses_only_train_and_validation(messages, classifier, tmp_path):
    config = replace(BASE, classifier=classifier)
    session = lab.train(config, lambda *args: None, output_dir=tmp_path)
    result = session.result
    run = tmp_path / result["run_id"]
    split = json.loads((run / "splits.json").read_text())
    points = result["points"]
    assert [p["id"] for p in points] == split["train"] + split["validation"]
    assert set(split["test"]).isdisjoint(p["id"] for p in points)
    layer = result["maps"]["tfidf"]
    assert np.shape(layer["coords"]) == (64, 2)
    assert np.isfinite(layer["coords"]).all()
    for index, detail in enumerate(layer["details"]):
        assert all(n["index"] != index and points[n["index"]]["train"] for n in detail["nearest"])
        assert sum(detail["scores"]) == pytest.approx(1, abs=2e-6)
    assert session.predict("intent2")["tfidf"]["predicted"] == 2
    assert lab.history(tmp_path)[0]["config"]["classifier"] == classifier
    assert result["metrics"]["tfidf"]["total"] == 40


def test_original_and_tuned_predictions_use_different_weights(messages, monkeypatch):
    class TinyModel:
        value = 1

    monkeypatch.setattr(workbench, "load_pretrained", lambda *args, **kwargs: TinyModel())
    monkeypatch.setattr(workbench, "encode", lambda m, t, texts: m.value)

    def tune(model, *args, **kwargs):
        model.value = 2

    monkeypatch.setattr(nlupp, "tune", tune)
    config = replace(BASE, models=["frozen", "tuned"])
    transforms = dict(workbench.encoders(config, messages, None, keep_frozen=True))
    assert transforms["frozen"](["text"]) == 1
    assert transforms["tuned"](["text"]) == 2


def test_loss_callback_records_every_batch(monkeypatch):
    import random

    labels = np.repeat(np.arange(4), 6)
    texts = np.arange(len(labels))
    model = torch.nn.Embedding(len(texts), 3)
    monkeypatch.setattr(nlupp, "embed", lambda m, t, ids: m(torch.tensor(ids)))
    trace = []
    nlupp.tune(
        model,
        None,
        texts,
        labels,
        random.Random(7),
        epochs=2,
        on_step=lambda epoch, loss: trace.append((epoch, loss)),
    )
    assert [e for e, _ in trace] == [1] * 12 + [2] * 12
    assert all(np.isfinite(loss) for _, loss in trace)


@pytest.fixture
def site(tmp_path):
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        http.lab = server.Workbench(BASE, tmp_path / "runs", tmp_path / "models")
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}", http.lab
        finally:
            http.shutdown()
            worker.join()


def test_local_server_and_request_validation(site):
    url, app = site
    with urlopen(url, timeout=3) as res:
        assert b"Embedding playground" in res.read()
    with urlopen(url + "/api/status", timeout=3) as res:
        assert json.load(res)["version"] == 0
    for path, value, origin, status in [
        ("/train", {}, "https://example.org", 403),
        ("/train", {**vars(BASE), "epochs": 21}, url, 400),
        ("/predict", {"text": "   "}, url, 400),
        ("/predict", {"text": "Test", "version": 1}, url, 409),
    ]:
        req = Request(
            url + "/api" + path,
            json.dumps(value).encode(),
            {"Origin": origin, "Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(req, timeout=3)
        assert exc.value.code == status
    assert not app.job["busy"]


def test_cancelling_keeps_existing_session(tmp_path):
    app = server.Workbench(BASE, tmp_path)
    previous = object()
    app.session = previous
    app.cancel.set()
    app.worker(BASE, save=True)
    assert not app.status()["busy"]
    assert app.session is previous
    assert not list(tmp_path.iterdir())


def test_csv_upload_training_and_export(site):
    url, app = site

    def post(path, data, origin=url):
        req = Request(
            url + "/api/" + path,
            json.dumps(data).encode(),
            {"Origin": origin, "Content-Type": "application/json"},
        )
        with urlopen(req, timeout=5) as res:
            return json.load(res)

    csv = "text,label\n" + "".join(
        f"message {i} category{k},label {k}\n" for k in range(5) for i in range(6)
    )
    payload = {"name": "sentences.csv", "csv": csv}
    for name, data, origin, status in [
        ("dataset", payload, "https://example.com", 403),
        ("dataset", {"name": "missing.csv"}, url, 400),
        ("dataset", {**payload, "csv": "text,label\njust one,a"}, url, 400),
        ("train", {**vars(BASE), "dataset_id": "0" * 64}, url, 400),
    ]:
        with pytest.raises(HTTPError) as exc:
            post(name, data, origin)
        assert exc.value.code == status
    info = post("dataset", payload)
    assert info["total"] == 30 and len(info["labels"]) == 5
    assert info["limits"]["6"] == 4 and info["limits"]["5"] == 5
    post("train", {**info["config"], "threshold": 0.95})
    deadline = time.monotonic() + 10
    while app.status()["busy"] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert app.session and app.version == 1, app.status()
    decision = post("predict", {"version": 1, "text": "unknown"})
    assert decision["tfidf"]["review"]
    with pytest.raises(HTTPError) as exc:
        post("export", {"version": 0, "model": "tfidf"})
    assert exc.value.code == 409
    with pytest.raises(HTTPError) as exc:
        post("export", {"version": 1, "model": "../escape"})
    assert exc.value.code == 400
    export = post("export", {"version": 1, "model": "tfidf"})
    directory = next(app.models.iterdir())
    assert export["path"] == str(directory)
    assert (directory / "vectorlab.json").is_file()
