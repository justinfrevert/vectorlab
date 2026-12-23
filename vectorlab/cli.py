"""Command line for training and reusing one classifier."""

import argparse
import json
from pathlib import Path

import torch

from experiments.config import MODELS
from experiments.data import read_csv

from .model import Classifier


def main():
    parser = argparse.ArgumentParser(description="Train and reuse a local text classifier.")
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train", help="Fit every distinct example in a text,label CSV")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True, help="New model directory")
    train.add_argument("--model", choices=MODELS, default="frozen")
    train.add_argument("--classifier", choices=("logistic", "knn"), default="logistic")
    train.add_argument("--neighbors", type=int, default=5)
    train.add_argument("--regularization-c", type=float, default=1.0)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument(
        "--threshold", type=float, default=0, help="Review scores below this value (0–1)"
    )
    predict = commands.add_parser("predict", help="Return a JSON decision for each message")
    predict.add_argument("messages", nargs="+")
    evaluate = commands.add_parser("evaluate", help="Score a saved model on a separate CSV")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--unknown-label", help="Test label for unsupported messages")
    for command in [predict, evaluate]:
        command.add_argument("--model", type=Path, required=True, help="Saved model directory")
        command.add_argument(
            "--threshold", type=float, help="Override the saved review cutoff (0–1)"
        )
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        if args.action == "train":
            if args.output.exists():
                raise ValueError(f"Output already exists. Choose a new directory: {args.output}")
            data = read_csv(args.data)
            options = {k: v for k, v in vars(args).items() if k not in ("action", "data", "output")}
            model = Classifier.fit_dataset(data, **options)
            model.save(args.output)
            result = {
                "saved": str(args.output),
                "examples": len(data.texts),
                "labels": model.labels,
            }
        else:
            model = Classifier.load(args.model)
            if args.action == "predict":
                for row in model.predict_many(args.messages, threshold=args.threshold):
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False))
                return
            result = model.evaluate(
                read_csv(args.data), unknown_label=args.unknown_label, threshold=args.threshold
            )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))
