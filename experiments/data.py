"""Load labeled text and choose one repeatable split for all representations."""

import csv
import hashlib
import json
import random
import tarfile
from dataclasses import dataclass, replace
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.model_selection import train_test_split

from . import nlupp
from .config import Config


def load_banking(cache_dir=Path(".lab-cache")):
    path = cache_dir / f"{nlupp.DATA_REV}.tar.gz" if cache_dir else None
    if path and path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(nlupp.DATA_URL, timeout=30) as response:
            raw = response.read()
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        banking = nlupp.load_domain(archive, "banking")
    if path and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return banking


@dataclass(frozen=True)
class Dataset:
    texts: np.ndarray
    labels: np.ndarray
    names: tuple[str, ...]
    title: str
    id: str

    @classmethod
    def banking(cls, texts, labels):
        return cls(texts, labels, nlupp.NAMES, "NLU++ Banking", "banking")

    @property
    def counts(self):
        return np.bincount(self.labels, minlength=len(self.names))

    def require_training(self, minimum=1):
        if len(self.names) < 2:
            raise ValueError("Training requires at least two different labels.")
        counts = self.counts
        if counts.min() < minimum:
            name = self.names[counts.argmin()]
            raise ValueError(
                f"Need at least {minimum} distinct examples per label. Check {name!r}."
            )

    def settings(self, base: Config, *, interactive=False):
        """Pick feasible defaults for a CSV, leaving validation rows in every class."""
        self.require_training(2)
        classes, total = len(self.names), len(self.labels)
        size = max(classes, min(base.validation_size, total // 5))
        limit = int((self.counts - validation_counts(self.counts, size)).min())
        if interactive:
            limit = min(limit, 75, 500 // classes)
        per_class = min(base.examples_per_class, limit)
        models = [m for m in base.models if m != "tuned" or per_class >= 5]
        return replace(
            base,
            dataset_id=self.id,
            models=models or ["tfidf"],
            validation_size=size,
            examples_per_class=per_class,
            neighbors=min(base.neighbors, per_class * classes),
        )


def labeled_rows(rows, title="Custom data"):
    """Assign stable class IDs and prevent repeated messages leaking across splits."""
    unique = {}
    digest = hashlib.sha256()
    for i, (text, label) in enumerate(rows, start=1):
        if not isinstance(text, str) or not isinstance(label, str):
            raise TypeError(f"Expected text and label strings in record {i}.")
        text, label = text.strip(), label.strip()
        if not text or not label or "\x00" in text + label:
            raise ValueError(f"Record {i} requires nonempty text and label fields without NULs.")
        key = " ".join(text.casefold().split())
        if key in unique:
            if unique[key][1] != label:
                raise ValueError(f"Conflicting labels for the same text in record {i}.")
            continue
        unique[key] = (text, label)
        digest.update(json.dumps([text, label]).encode() + b"\n")
    if not unique:
        raise ValueError("Provide at least one labeled message.")
    texts, labels = zip(*unique.values(), strict=True)
    names = tuple(sorted(set(labels)))
    lookup = {name: i for i, name in enumerate(names)}
    return Dataset(
        np.array(texts, dtype=object),
        np.array([lookup[x] for x in labels]),
        names,
        title,
        digest.hexdigest(),
    )


def parse_csv(content: str, title="Custom CSV"):
    reader = csv.reader(StringIO(content.removeprefix("\ufeff"), newline=""), strict=True)
    try:
        header = [key.strip() for key in next(reader, [])]
        if header.count("text") != 1 or header.count("label") != 1:
            raise ValueError("Expected a UTF-8 CSV with text,label columns.")
        x, y = header.index("text"), header.index("label")

        def records():
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"Wrong number of columns near line {reader.line_num}.")
                yield row[x], row[y]

        return labeled_rows(records(), title)
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV near line {reader.line_num}: {exc}") from exc


def read_csv(path):
    path = Path(path)
    return parse_csv(path.read_bytes().decode("utf-8-sig"), path.name)


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def validation_counts(counts, size):
    """Allocate proportionally, reserving at least one row on each side per label."""
    n = len(counts)
    if counts.min() < 2 or not n <= size <= counts.sum() - n:
        raise ValueError(
            "validation_size must leave at least one train and validation row per label"
        )
    capacity = counts - 2
    quota = capacity * (size - n) / max(1, capacity.sum())
    allocation = np.floor(quota).astype(int) + 1
    remainder = size - allocation.sum()
    allocation[np.argsort(-(quota % 1), kind="stable")[:remainder]] += 1
    return allocation


def make_split(labels: np.ndarray, config: Config, names=None) -> Split:
    classes, counts = np.unique(labels, return_counts=True)
    n = len(classes)
    if n < 2:
        raise ValueError("Training requires at least two labels.")
    config.check_training_size(n * config.examples_per_class)
    if config.dataset_id == "banking":
        # Match the original pilot exactly. Keep its test set out of the workbench.
        pool, test = train_test_split(
            np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=0
        )
        if not n <= config.validation_size <= len(pool) - n:
            raise ValueError("validation_size must leave room for every class in both sets")
        candidates, validation = train_test_split(
            pool, test_size=config.validation_size, stratify=labels[pool], random_state=0
        )
        if len(np.unique(labels[validation])) != n:
            raise ValueError("Increase validation_size to include every class")
    else:
        # Custom tasks supply their own independent test data to 'vectorlab evaluate'.
        sizes = validation_counts(counts, config.validation_size)
        split_rng = np.random.default_rng(0)
        groups = [split_rng.permutation(np.flatnonzero(labels == k)) for k in classes]
        validation = np.concatenate([g[:s] for g, s in zip(groups, sizes, strict=True)])
        candidates = np.concatenate([g[s:] for g, s in zip(groups, sizes, strict=True)])
        test = np.array([], dtype=int)

    # Shuffle before slicing so a larger sample includes all of a smaller one.
    rng = random.Random(config.seed)
    train = []
    for i, label in enumerate(classes):
        choices = candidates[labels[candidates] == label].tolist()
        if len(choices) < config.examples_per_class:
            name = names[i] if names is not None else label
            raise ValueError(
                f"Only {len(choices)} '{name}' examples available for training. "
                "Reduce examples_per_class or validation_size."
            )
        rng.shuffle(choices)
        train.extend(choices[: config.examples_per_class])
    return Split(np.array(train), validation, test)
