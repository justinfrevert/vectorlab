"""Read a TOML file or replay a saved run, then apply command-line overrides."""

import json
import math
import re
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib


MODELS = ("tfidf", "frozen", "tuned")
DEFAULT_CONFIG = Path(__file__).with_name("default.toml")


def check_threshold(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("threshold must be a number between 0 and 1")
    return value


@dataclass(frozen=True)
class Config:
    models: list[str]
    examples_per_class: int
    seed: int
    validation_size: int
    epochs: int
    learning_rate: float
    classifier: str = "logistic"
    neighbors: int = 5
    regularization_c: float = 1.0
    threshold: float = 0.0
    dataset_id: str = "banking"

    def __post_init__(self):
        if not isinstance(self.models, list) or not self.models:
            raise ValueError("models must be a nonempty list")
        if any(name not in MODELS for name in self.models):
            raise ValueError(f"models must come from {MODELS}")
        if len(set(self.models)) != len(self.models):
            raise ValueError("models must not contain duplicates")
        for key in ("examples_per_class", "validation_size", "epochs"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 4294967295")
        if type(self.learning_rate) not in (int, float) or not (0 < self.learning_rate < math.inf):
            raise ValueError("learning_rate must be a finite positive number")
        # Each example needs four *other* examples with the same label in tune().
        if "tuned" in self.models and self.examples_per_class < 5:
            raise ValueError("tuned needs at least 5 examples_per_class")
        if self.classifier not in ("logistic", "knn"):
            raise ValueError("Choose logistic or knn for the classifier")
        if type(self.neighbors) is not int or self.neighbors < 1:
            raise ValueError("neighbors must be a positive integer")
        check_threshold(self.threshold)
        if not isinstance(self.dataset_id, str) or not re.fullmatch(
            r"banking|[0-9a-f]{64}", self.dataset_id
        ):
            raise ValueError("Invalid dataset ID")
        if (
            type(self.regularization_c) not in (float, int)
            or not 0 < self.regularization_c < math.inf
        ):
            raise ValueError("regularization_c must be a finite positive number")

    def check_training_size(self, count):
        if self.classifier == "knn" and self.neighbors > count:
            raise ValueError(f"Choose at most {count} neighbors for this training set.")


def load_config(path: Path, **overrides) -> Config:
    with path.open("rb") as file:
        values = json.load(file) if path.suffix == ".json" else tomllib.load(file)
    if not isinstance(values, dict):
        raise TypeError("Expected a configuration object")
    values.update({key: value for key, value in overrides.items() if value is not None})
    expected = {field.name for field in fields(Config)}
    if unknown := values.keys() - expected:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    required = {field.name for field in fields(Config) if field.default is MISSING}
    if missing := required - values.keys():
        raise ValueError(f"Missing settings: {', '.join(sorted(missing))}")
    return Config(**values)
