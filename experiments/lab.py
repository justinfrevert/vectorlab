"""The browser workbench. Keep trained models in RAM for interactive predictions."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import issparse
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

from vectorlab import Classifier

from .config import Config
from .data import Dataset, load_banking, make_split
from .report import evaluate, save_run, write_json
from .workbench import encoders, make_classifier


def check_settings(config: Config):
    """Bound training work and input sizes for the interactive server."""
    minimum = 20 if config.dataset_id == "banking" else 2
    if not 1 <= config.examples_per_class <= 75 or not minimum <= config.validation_size <= 200:
        raise ValueError(f"Choose 1–75 examples per label and {minimum}–200 validation messages.")
    if config.epochs > 5 or not 1e-7 <= config.learning_rate <= 0.001:
        raise ValueError("Use 1–5 epochs and a learning rate between 0.0000001 and 0.001.")
    if not 0.001 <= config.regularization_c <= 1000:
        raise ValueError("Choose a classifier C between 0.001 and 1000.")


def project(features):
    """Unsupervised 2D layout. Intent labels never enter the projection."""
    # Wide text vocabularies can use more memory than the input CSV when densified.
    if issparse(features) and math.prod(features.shape) < 2_000_000:
        features = features.toarray()
    # Small matrices perform better without a large pool of BLAS threads.
    with threadpool_limits(limits=1):
        coords = TSNE(
            perplexity=min(10, (features.shape[0] - 1) / 3),
            init="random",
            random_state=7,
            learning_rate="auto",
            max_iter=800,
        ).fit_transform(features)
    # Put the longest axis along the width of the map. This is a rotation.
    coords -= coords.mean(axis=0)
    axes = np.linalg.eigh(coords.T @ coords)[1][:, ::-1]
    return (coords @ axes).round(4).tolist()


def nearest(similarities, count=3):
    return [
        {"index": int(i), "similarity": round(float(similarities[i]), 4)}
        for i in np.argsort(-similarities, kind="stable")[:count]
        if np.isfinite(similarities[i])
    ]


@dataclass
class Layer:
    transform: object
    classifier: object
    training: object
    threshold: float

    def describe(self, features, training_rows=0):
        scores = self.classifier.predict_proba(features)
        similarities = cosine_similarity(features, self.training)
        # Training examples should never be their own nearest neighbor.
        np.fill_diagonal(similarities[:training_rows], -np.inf)
        return [
            {
                "scores": [round(float(p), 6) for p in probabilities],
                "predicted": int(self.classifier.classes_[probabilities.argmax()]),
                "review": bool(probabilities.max() < self.threshold),
                "nearest": nearest(sim),
            }
            for probabilities, sim in zip(scores, similarities, strict=True)
        ]


@dataclass
class Session:
    layers: dict
    result: dict

    def predict(self, text):
        return {
            name: layer.describe(layer.transform([text]))[0] for name, layer in self.layers.items()
        }

    def export(self, name, path):
        if not isinstance(name, str) or name not in self.layers:
            raise ValueError("Choose a representation from the active experiment.")
        layer = self.layers[name]
        support = None
        if self.result["config"]["classifier"] == "knn":
            ids = [p["label"] for p in self.result["points"] if p["train"]]
            support = (layer.training, np.array(ids))
        model = Classifier(
            name,
            tuple(self.result["labels"]),
            layer.transform,
            layer.classifier,
            layer.threshold,
            support,
        )
        return model.save(path)


def train(config: Config, progress, *, output_dir=None, cache_dir=Path(".lab-cache"), dataset=None):
    """Build a complete session before replacing the one shown in the browser."""
    check_settings(config)
    torch.set_num_threads(4)
    progress("Reading messages", 2)
    if config.dataset_id == "banking":
        dataset = Dataset.banking(*load_banking(cache_dir))
    if dataset is None or dataset.id != config.dataset_id:
        raise ValueError("Select the original CSV again to run this experiment.")
    if config.examples_per_class * len(dataset.names) > 500:
        raise ValueError("Choose at most 500 training messages for the interactive map.")
    texts, labels = dataset.texts, dataset.labels
    split = make_split(labels, config, dataset.names)
    train_x, train_y = texts[split.train], labels[split.train]
    val_x, val_y = texts[split.validation], labels[split.validation]
    ids = np.concatenate([split.train, split.validation])
    points = [
        {"id": int(i), "text": str(texts[i]), "label": int(labels[i]), "train": k < len(train_x)}
        for k, i in enumerate(ids)
    ]
    layers, maps, metrics, predictions, losses = {}, {}, {}, [], []
    total_steps = config.epochs * math.ceil(len(train_x) * 8 / 16)

    def step(epoch, loss):
        losses.append(round(loss, 6))
        progress(
            f"Epoch {epoch}/{config.epochs} · batch {len(losses)}/{total_steps}",
            45 + 40 * len(losses) / total_steps,
            losses[-1],
        )

    progress("Preparing encoders", 7)
    for name, transform in encoders(config, train_x, train_y, keep_frozen=True, on_step=step):
        progress(f"Encoding messages · {name}", {"tfidf": 10, "frozen": 26, "tuned": 86}[name])
        training, validation = transform(train_x), transform(val_x)
        head = make_classifier(config).fit(training, train_y)
        rows, metrics[name] = evaluate(
            name, head, validation, split.validation, val_x, val_y, dataset.names, config.threshold
        )
        predictions.extend(rows)
        layer = layers[name] = Layer(transform, head, training, config.threshold)
        progress(f"Mapping vectors · {name}", {"tfidf": 18, "frozen": 38, "tuned": 93}[name])
        if issparse(training):
            from scipy.sparse import vstack

            features = vstack([training, validation])
        else:
            features = np.concatenate([training, validation])
        maps[name] = {
            "coords": project(features),
            "details": layer.describe(features, len(train_x)),
            "dimensions": int(features.shape[1]),
        }

    progress("Finishing report", 99)
    result = {
        "config": asdict(config),
        "points": points,
        "maps": maps,
        "metrics": metrics,
        "labels": list(dataset.names),
        "dataset": dataset.title,
        "losses": losses,
        "run_id": None,
        "test_count": len(split.test),
        "total": len(texts),
    }
    if output_dir is not None:
        run = save_run(output_dir, config, split, predictions, metrics, dataset)
        result["run_id"] = run.name
        write_json(run / "loss.json", losses)
    return Session(layers, result)


def history(directory):
    """Include the original command-line workbench reports, too."""
    reports = []
    for file in sorted(directory.glob("*/metrics.json"), reverse=True):
        folder = file.parent
        if folder.is_symlink():
            continue
        try:
            config = Config(**json.loads((folder / "config.json").read_text()))
            metrics = json.loads(file.read_text())["validation"]
            dataset = json.loads((folder / "splits.json").read_text())["dataset"]
            reports.append(
                {
                    "id": folder.name,
                    "config": asdict(config),
                    "metrics": metrics,
                    "dataset": dataset,
                }
            )
        except (OSError, TypeError, ValueError, KeyError):
            continue
    return reports
