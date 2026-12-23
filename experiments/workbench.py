"""Run one experiment. Use 'uv run experiment --help' for configuration options."""

import argparse
import random
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from transformers import AutoModel, AutoTokenizer

from . import nlupp
from .config import DEFAULT_CONFIG, MODELS, Config, load_config
from .data import Dataset, load_banking, make_split, read_csv
from .report import evaluate, save_run


@torch.no_grad()
def encode(model, tokenizer, texts):
    model.eval()
    batches = [nlupp.embed(model, tokenizer, texts[i : i + 32]) for i in range(0, len(texts), 32)]
    return torch.cat(batches).numpy()


@dataclass
class EmbeddingEncoder:
    model: object
    tokenizer: object

    def __call__(self, texts):
        return encode(self.model, self.tokenizer, texts)


class WordEncoder(TfidfVectorizer):
    def __call__(self, texts):
        return self.transform(texts)


def make_classifier(config):
    if config.classifier == "knn":
        return KNeighborsClassifier(
            n_neighbors=config.neighbors, metric="cosine", weights="distance"
        )
    return LogisticRegression(max_iter=1000, C=config.regularization_c)


def load_pretrained(loader, **kwargs):
    # Reuse the pinned local checkpoint without contacting the Hub on every run.
    try:
        return loader.from_pretrained(
            nlupp.MODEL, revision=nlupp.MODEL_REV, local_files_only=True, **kwargs
        )
    except OSError:
        return loader.from_pretrained(nlupp.MODEL, revision=nlupp.MODEL_REV, **kwargs)


def encoders(config, train_texts, train_labels, *, keep_frozen=False, on_step=None):
    """Each result is a function mapping a list of strings to numeric features."""
    if "tfidf" in config.models:
        # A corpus of single characters or symbols has no default word tokens.
        analyzer = "word" if any(re.search(r"\w\w", text) for text in train_texts) else "char"
        yield "tfidf", WordEncoder(ngram_range=(1, 2), analyzer=analyzer).fit(train_texts)

    if "frozen" not in config.models and "tuned" not in config.models:
        return

    print("Loading MiniLM...", file=sys.stderr, flush=True)
    torch.manual_seed(config.seed)
    tokenizer = load_pretrained(AutoTokenizer)
    model = load_pretrained(AutoModel, use_safetensors=True)
    if "frozen" in config.models:
        yield "frozen", EmbeddingEncoder(model, tokenizer)
    if "tuned" in config.models:
        # The website keeps the original encoder available for new messages.
        if keep_frozen and "frozen" in config.models:
            model = deepcopy(model)
        print(f"Fine-tuning for {config.epochs} epoch(s)...", file=sys.stderr, flush=True)
        nlupp.tune(
            model,
            tokenizer,
            train_texts,
            train_labels,
            random.Random(config.seed),
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            on_step=on_step,
        )
        yield "tuned", EmbeddingEncoder(model, tokenizer)


def representations(config, train_texts, train_labels, validation_texts):
    """Yield training and validation features. Only training data goes into fit/tune."""
    for name, transform in encoders(config, train_texts, train_labels):
        yield name, transform(train_texts), transform(validation_texts)


def run(config: Config, output_dir: Path, dataset=None) -> Path:
    torch.set_num_threads(4)
    if dataset is None and config.dataset_id == "banking":
        dataset = Dataset.banking(*load_banking())
    if dataset is None or dataset.id != config.dataset_id:
        raise ValueError("Supply the original CSV with --data to replay this configuration.")
    texts, labels = dataset.texts, dataset.labels
    split = make_split(labels, config, dataset.names)
    print(
        f"{dataset.title} | {len(split.train)} train | {len(split.validation)} validation | "
        f"{len(split.test)} test (reserved)",
        flush=True,
    )

    train_texts, train_labels = texts[split.train], labels[split.train]
    val_texts, val_labels = texts[split.validation], labels[split.validation]
    predictions, metrics = [], {}
    for name, train_x, val_x in representations(config, train_texts, train_labels, val_texts):
        head = make_classifier(config).fit(train_x, train_labels)
        rows, scores = evaluate(
            name,
            head,
            val_x,
            split.validation,
            val_texts,
            val_labels,
            dataset.names,
            config.threshold,
        )
        predictions.extend(rows)
        metrics[name] = scores
        print(
            f"{name:8} {scores['correct']}/{scores['total']} correct   "
            f"macro F1 {scores['macro_f1']:.3f}",
            flush=True,
        )
        if config.threshold:
            print(f"         {scores['reviewed']} for review   coverage {scores['coverage']:.1%}")

    return save_run(output_dir, config, split, predictions, metrics, dataset)


def main():
    parser = argparse.ArgumentParser(
        description="Compare classifiers on NLU++ Banking or your own labeled CSV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Settings file or a saved config.json (defaults adapt to your CSV)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs"),
        help="Parent folder for timestamped runs (default runs/)",
    )
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--data", type=Path, help="UTF-8 CSV containing text,label columns")
    parser.add_argument("--classifier", choices=("logistic", "knn"))
    parser.add_argument("--neighbors", type=int)
    parser.add_argument("--regularization-c", type=float)
    parser.add_argument("--threshold", type=float, help="Review scores below this value (0–1)")
    parser.add_argument("--examples-per-class", type=int)
    parser.add_argument(
        "--seed", type=int, help="Change the training sample, keeping validation fixed"
    )
    parser.add_argument("--validation-size", type=int, help="Total number of validation messages")
    parser.add_argument("--epochs", type=int, help="Passes over training pairs for the tuned model")
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    try:
        config = load_config(args.config or DEFAULT_CONFIG)
        dataset = read_csv(args.data) if args.data else None
        if dataset is not None and config.dataset_id == "banking":
            config = (
                replace(config, dataset_id=dataset.id) if args.config else dataset.settings(config)
            )
        overrides = {k: v for k, v in vars(args).items() if k in vars(config) and v is not None}
        path = run(replace(config, **overrides), args.output_dir, dataset)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Report saved in {path}")


if __name__ == "__main__":
    main()
