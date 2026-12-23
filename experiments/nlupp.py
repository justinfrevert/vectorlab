# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "numpy==2.2.6", "scikit-learn==1.7.2", "torch==2.10.0", "transformers==4.57.3",
# ]
# ///
"""Can an intent classifier trained on banking requests transfer to hotels?"""

import json
import random
import re
import tarfile
from io import BytesIO
from urllib.request import urlopen

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

DATA_REV = "57ec275d8078af65b7731c2a98be812d844a6d6b"
DATA_URL = f"https://codeload.github.com/PolyAI-LDN/task-specific-datasets/tar.gz/{DATA_REV}"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LABELS = (
    "cancel_close_leave_freeze",
    "change",
    "make_open_apply_setup_get_activate",
    "wrong_notworking_notshowing",
)
NAMES = ("cancel", "change", "create", "problem")
SEEDS = (7, 13, 42)
PER_CLASS = 32


def load_domain(archive, domain):
    """Keep exactly one of the four target tags. Ignore unrelated annotations."""
    unique = {}
    for fold in range(20):
        path = f"task-specific-datasets-{DATA_REV}/nlupp/data/{domain}/fold{fold}.json"
        with archive.extractfile(path) as file:
            rows = json.load(file)
        for row in rows:
            tags = set(LABELS).intersection(row.get("intents", []))
            if len(tags) == 1:
                key = " ".join(re.findall(r"\w+", row["text"].casefold()))
                unique.setdefault(key, (row["text"], LABELS.index(tags.pop())))
    texts, labels = zip(*unique.values(), strict=True)
    return np.array(texts), np.array(labels)


def embed(model, tokenizer, texts):
    """Average token vectors, ignoring padding, then give each vector length one."""
    tokens = tokenizer(
        list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt"
    )
    hidden = model(**tokens).last_hidden_state
    mask = tokens.attention_mask.unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return torch.nn.functional.normalize(pooled, dim=1)


def tune(model, tokenizer, texts, labels, rng, *, epochs=1, learning_rate=2e-5, on_step=None):
    # Only training messages enter the pairs. Each gets four partners of each kind.
    pairs = []
    for i, label in enumerate(labels):
        for same in (True, False):
            pool = [j for j, other in enumerate(labels) if j != i and (label == other) == same]
            pairs.extend((i, j, float(same)) for j in rng.sample(pool, 4))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        rng.shuffle(pairs)
        for start in range(0, len(pairs), 16):
            left, right, targets = zip(*pairs[start : start + 16], strict=True)
            optimizer.zero_grad()
            a, b = embed(model, tokenizer, texts[list(left + right)]).chunk(2)
            similarity = (a * b).sum(dim=1)  # Cosine similarity for unit vectors
            loss = torch.nn.functional.mse_loss(similarity, torch.tensor(targets))
            loss.backward()
            optimizer.step()
            if on_step is not None:
                on_step(epoch + 1, loss.item())


def compare(name, features, train_y, bank_y, hotel_y):
    # Fit a fresh classifier for each representation, using identical labels.
    n = len(train_y)
    head = LogisticRegression(max_iter=1000).fit(features[:n], train_y)
    bank, hotel = np.split(head.predict(features[n:]), [len(bank_y)])
    scores = [f1_score(bank_y, bank, average="macro"), f1_score(hotel_y, hotel, average="macro")]
    print(f"{name:12} {scores[0]:.4f} banking   {scores[1]:.4f} hotels")
    return scores, head


@torch.no_grad()
def illustrate(model, tokenizer, head):
    # Handwritten probes only. These do not contribute to the test scores.
    examples = [
        (
            "I need to cancel my hotel booking.",
            "Please cancel my bank transfer.",
            "I need to change my hotel booking.",
        ),
        ("My room key doesn't work.", "My card stopped working.", "I need a new room key."),
        (
            "Please call off my reservation.",
            "Please cancel my bank transfer.",
            "Move my reservation to Friday.",
        ),
    ]
    for query, same_action, same_topic in examples:
        vectors = embed(model, tokenizer, [query, same_action, same_topic]).numpy()
        scores = vectors[1:] @ vectors[0]
        predicted = NAMES[head.predict(vectors[:1])[0]]
        print(f"  {query} → {predicted}   same action {scores[0]:.3f}   same topic {scores[1]:.3f}")


def experiment(seed, tokenizer, banking, hotels):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x, y = banking
    xh, yh = hotels
    # Fix both test sets across runs. Only resample the training examples.
    pool, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
    train = [
        i
        for label in range(len(LABELS))
        for i in rng.sample(pool[y[pool] == label].tolist(), PER_CLASS)
    ]
    texts = np.concatenate([x[train], x[test], xh])
    print(f"\nSeed {seed} • train {len(train)} • banking test {len(test)} • hotel test {len(yh)}")
    tfidf = TfidfVectorizer(ngram_range=(1, 2)).fit(x[train])
    baseline, _ = compare("TF-IDF", tfidf.transform(texts), y[train], y[test], yh)
    results = [baseline]
    model = AutoModel.from_pretrained(MODEL, revision=MODEL_REV, use_safetensors=True)
    for name in ("Frozen", "Fine-tuned"):
        if name == "Fine-tuned":
            tune(model, tokenizer, x[train], y[train], rng)
        model.eval()
        with torch.no_grad():
            vectors = torch.cat(
                [embed(model, tokenizer, texts[k : k + 32]) for k in range(0, len(texts), 32)]
            )
        scores, head = compare(name, vectors.numpy(), y[train], y[test], yh)
        if seed == SEEDS[0]:
            illustrate(model, tokenizer, head)
        results.append(scores)
    return results


def main():
    torch.set_num_threads(4)
    with urlopen(DATA_URL, timeout=30) as response:
        data = BytesIO(response.read())
    with tarfile.open(fileobj=data, mode="r:gz") as archive:
        banking = load_domain(archive, "banking")
        hotels = load_domain(archive, "hotels")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    runs = [experiment(seed, tokenizer, banking, hotels) for seed in SEEDS]
    print("\nMean macro F1")
    for name, (bank, hotel) in zip(
        ("TF-IDF", "Frozen", "Fine-tuned"), np.mean(runs, axis=0), strict=True
    ):
        print(f"{name:12} {bank:.4f} banking   {hotel:.4f} hotels")


if __name__ == "__main__":
    main()
