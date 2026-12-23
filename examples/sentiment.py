"""Run with uv run examples/sentiment.py. See README for data credit and design."""

import argparse
import hashlib
import random
from io import BytesIO
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from zipfile import ZipFile

import torch

from experiments.data import labeled_rows
from vectorlab import Classifier

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"


def load_reviews(archive, source):
    data = archive.read(f"sentiment labelled sentences/{source}_labelled.txt")
    labels = {"0": "negative", "1": "positive"}
    rows = [line.rsplit("\t", 1) for line in data.decode().splitlines()]
    return labeled_rows((text, labels[y]) for text, y in rows)


def main():
    parser = argparse.ArgumentParser(description="Amazon to Yelp sentiment transfer")
    parser.add_argument("--archive", type=Path, help="Optional local copy of the UCI zip")
    args = parser.parse_args()
    if args.archive:
        raw = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        parser.error("Unexpected UCI archive. Check the dataset revision.")
    with ZipFile(BytesIO(raw)) as archive:
        amazon = load_reviews(archive, "amazon_cells")
        yelp = load_reviews(archive, "yelp")

    def normalize(text):
        return " ".join(text.casefold().split())

    # Fix the test set before sampling. Exclude even potential training duplicates.
    source = set(map(normalize, amazon.texts))
    test = labeled_rows(
        (text, yelp.names[label])
        for text, label in zip(yelp.texts, yelp.labels, strict=True)
        if normalize(text) not in source
    )
    print(f"Training on 64 Amazon reviews. Testing on {len(test.texts)} Yelp reviews.")
    torch.set_num_threads(4)
    scores = {name: [] for name in ("tfidf", "frozen", "tuned")}
    for seed in (7, 13, 42):
        rng = random.Random(seed)
        rows = [
            (text, name)
            for i, name in enumerate(amazon.names)
            for text in rng.sample(amazon.texts[amazon.labels == i].tolist(), 32)
        ]
        texts, labels = zip(*rows, strict=True)
        for name, results in scores.items():
            clf = Classifier.fit(texts, labels, model=name, seed=seed)
            score = clf.evaluate(test)["macro_f1"]
            results.append(score)
            print(f"Seed {seed:2}   {name:6}   macro F1 {score:.4f}", flush=True)
    for name, results in scores.items():
        print(f"{name:6}   mean {mean(results):.4f}   range {min(results):.4f}–{max(results):.4f}")


if __name__ == "__main__":
    main()
