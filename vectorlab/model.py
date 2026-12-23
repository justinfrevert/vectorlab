"""Single-model inference and a portable, data-only model directory."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from transformers import AutoModel, AutoTokenizer

from experiments.config import MODELS, Config, check_threshold
from experiments.data import Dataset, labeled_rows
from experiments.report import routing_metrics, write_json
from experiments.workbench import EmbeddingEncoder, WordEncoder, encoders, make_classifier


@dataclass
class Classifier:
    """Use fit() for a new classifier or load() for a previously saved model."""

    model: str
    labels: tuple[str, ...]
    encoder: WordEncoder | EmbeddingEncoder
    head: LogisticRegression | KNeighborsClassifier
    threshold: float = 0.0
    # Only the distance-based classifier needs its training vectors at inference.
    neighbors: tuple | None = None

    @classmethod
    def fit(cls, texts, labels, **options):
        """Fit all distinct labeled examples. See fit_dataset for keyword arguments."""
        if isinstance(texts, str) or isinstance(labels, str):
            raise TypeError("Pass sequences of messages and labels.")
        return cls.fit_dataset(labeled_rows(zip(texts, labels, strict=True)), **options)

    @classmethod
    def fit_dataset(
        cls,
        dataset: Dataset,
        *,
        model="frozen",
        classifier="logistic",
        threshold=0.0,
        neighbors=5,
        regularization_c=1.0,
        seed=7,
        epochs=1,
        learning_rate=2e-5,
    ):
        dataset.require_training(5 if model == "tuned" else 1)
        config = Config(
            models=[model],
            examples_per_class=int(dataset.counts.min()),
            seed=seed,
            validation_size=1,
            epochs=epochs,
            learning_rate=learning_rate,
            classifier=classifier,
            neighbors=neighbors,
            regularization_c=regularization_c,
            threshold=threshold,
        )
        config.check_training_size(len(dataset.texts))
        _, encoder = next(encoders(config, dataset.texts, dataset.labels))
        features = encoder(dataset.texts)
        head = make_classifier(config).fit(features, dataset.labels)
        support = (features, dataset.labels) if classifier == "knn" else None
        return cls(model, dataset.names, encoder, head, threshold, support)

    def predict(self, text: str, *, threshold=None):
        """Return the best suggestion and a nullable routing decision."""
        return self.predict_many([text], threshold=threshold)[0]

    def predict_many(self, texts, *, threshold=None):
        cutoff = self.threshold if threshold is None else check_threshold(threshold)
        if isinstance(texts, str):
            raise TypeError("Use predict() for a single message.")
        texts = list(texts)
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Each message must be a nonempty string.")
        if not texts:
            return []
        scores = self.head.predict_proba(self.encoder([t.strip() for t in texts]))
        results = []
        for row in scores:
            best = int(row.argmax())
            score = float(row[best])
            suggestion = self.labels[self.head.classes_[best]]
            review = score < cutoff
            results.append(
                {
                    "label": None if review else suggestion,
                    "suggestion": suggestion,
                    "score": score,
                    "review": review,
                }
            )
        return results

    def evaluate(self, dataset: Dataset, *, unknown_label=None, threshold=None):
        """Score supported labels separately from explicit unsupported examples."""
        if unknown_label in self.labels:
            raise ValueError("The unknown label must be different from every training label.")
        extra = set(dataset.names) - set(self.labels) - {unknown_label}
        if extra:
            raise ValueError(f"Unrecognized test labels: {sorted(extra)}. Check --unknown-label.")
        expected = np.array(dataset.names, dtype=object)[dataset.labels]
        known = expected != unknown_label
        predictions = self.predict_many(dataset.texts, threshold=threshold)
        top = np.array([p["suggestion"] for p in predictions], dtype=object)
        accepted = np.array([not p["review"] for p in predictions])
        correct = top == expected
        return {
            "threshold": self.threshold if threshold is None else threshold,
            "total": len(expected),
            "supported": int(known.sum()),
            "accuracy": float(correct[known].mean()) if known.any() else None,
            "macro_f1": float(f1_score(expected[known], top[known], average="macro"))
            if known.any()
            else None,
            **routing_metrics(correct, accepted),
            "unsupported": int((~known).sum()),
            "unsupported_accepted": int(accepted[~known].sum()),
            "unsupported_acceptance_rate": float(accepted[~known].mean())
            if (~known).any()
            else None,
        }

    def save(self, directory):
        """Write to a new directory, publishing the bundle only after all files succeed."""
        path = Path(directory)
        if path.exists():
            raise FileExistsError(f"Output already exists. Choose a new directory: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            root = Path(temp) / "model"
            root.mkdir()
            info = {
                "format": 1,
                "model": self.model,
                "labels": self.labels,
                "threshold": self.threshold,
            }
            arrays = {}
            if self.model == "tfidf":
                info["analyzer"] = self.encoder.analyzer
                info["vocabulary"] = self.encoder.get_feature_names_out().tolist()
                arrays["idf"] = self.encoder.idf_
            else:
                self.encoder.model.save_pretrained(root / "encoder", safe_serialization=True)
                self.encoder.tokenizer.save_pretrained(root / "encoder")
            if isinstance(self.head, LogisticRegression):
                info["classifier"] = "logistic"
                arrays.update(coef=self.head.coef_, intercept=self.head.intercept_)
            else:
                info.update(classifier="knn", neighbors=self.head.n_neighbors)
                features, arrays["targets"] = self.neighbors
                if sparse.issparse(features):
                    sparse.save_npz(root / "features.npz", features)
                else:
                    arrays["features"] = features
            np.savez_compressed(root / "weights.npz", **arrays)
            write_json(root / "vectorlab.json", info)
            root.rename(path)
        return path

    @classmethod
    def load(cls, directory):
        """Load only local files. No pickle deserialization or model downloads."""
        root = Path(directory)
        info = json.loads((root / "vectorlab.json").read_text(encoding="utf-8"))
        if not isinstance(info, dict) or info.get("format") != 1 or info.get("model") not in MODELS:
            raise ValueError("Unsupported VectorLab model format.")
        model = info["model"]
        labels = tuple(info["labels"])
        if len(set(labels)) != len(labels) or len(labels) < 2:
            raise ValueError("Invalid saved labels.")
        support = None
        with np.load(root / "weights.npz", allow_pickle=False) as arrays:
            if model == "tfidf":
                encoder = WordEncoder(
                    ngram_range=(1, 2),
                    vocabulary=info["vocabulary"],
                    analyzer=info.get("analyzer", "word"),
                )
                encoder.idf_ = arrays["idf"]
            else:
                source = root / "encoder"
                encoder = EmbeddingEncoder(
                    AutoModel.from_pretrained(source, use_safetensors=True, local_files_only=True),
                    AutoTokenizer.from_pretrained(source, local_files_only=True),
                )
            if info["classifier"] == "logistic":
                head = LogisticRegression()
                head.classes_ = np.arange(len(labels))
                head.coef_, head.intercept_ = arrays["coef"], arrays["intercept"]
                head.n_features_in_ = head.coef_.shape[1]
                if head.coef_.shape[0] != (1 if len(labels) == 2 else len(labels)):
                    raise ValueError("Weights do not match saved labels.")
            elif info["classifier"] == "knn":
                features = (
                    sparse.load_npz(root / "features.npz")
                    if model == "tfidf"
                    else arrays["features"]
                )
                support = (features, arrays["targets"])
                head = KNeighborsClassifier(
                    n_neighbors=info["neighbors"], metric="cosine", weights="distance"
                ).fit(*support)
                if not np.array_equal(head.classes_, np.arange(len(labels))):
                    raise ValueError("Training vectors do not match saved labels.")
            else:
                raise ValueError("Unsupported classifier.")
        return cls(model, labels, encoder, head, check_threshold(info["threshold"]), support)
