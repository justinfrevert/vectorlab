# VectorLab

Train a text classifier on your own labels, compare models on the same messages, and see which predictions changed after fine-tuning. The browser, command line and Python API all run locally on the CPU.

## Try the banking demo

From a checkout with [uv](https://docs.astral.sh/uv/) installed, run the following command. VectorLab supports Python 3.10–3.13.

```sh
uv run --locked lab
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). First use downloads the dependencies, the public NLU++ dataset and a pinned MiniLM checkpoint. To change the port, use `uv run lab --port 8766`. Stop the server with Ctrl+C.

![Banking demo showing a map of labeled messages, validation scores and a cancellation prediction](docs/playground.png)

Select a dot with a ring to inspect a validation mistake. Switch between **Frozen** and **Fine-tuned**, then open **Neighbors**. The map projects the vectors into two dimensions with t-SNE. The classifier and neighbor search use the original vectors. See the [banking walkthrough](BANKING.md) for the training code, sample sizes, benchmark and exercises.

## Train a reusable classifier

Start with the included [36 issue reports](examples/issues.csv) or supply a UTF-8 CSV with a header and one label per message. For example, these are three rows from the sample file.

```csv
text,label
The app crashes when I open a second workspace,bug
Please add a dark theme,feature
How do I change my email address?,question
```

```sh
uv run vectorlab train --data examples/issues.csv --output models/issues
uv run vectorlab predict --model models/issues "The login button stopped working"
```

The first command fits frozen MiniLM and logistic regression on **all distinct training messages**. It saves a self-contained model in a new directory. Choose a fresh path for each training run. The second command prints one JSON object per input message. This example shows the result of a local run.

```json
{"label":"bug","suggestion":"bug","score":0.6451442960727135,"review":false}
```

Change the representation with `--model tfidf`, `--model frozen` or `--model tuned`. Use `--classifier knn --neighbors 3` for cosine-distance weighted voting. TF-IDF on a local CSV works offline once the Python dependencies are installed. Use `uv run vectorlab train --help` for all options.

The loader accepts additional columns and quoted multiline text. It trims whitespace and keeps label spelling and case. Messages that differ only in case or whitespace count once. Conflicting labels for the same message produce an error. Use at least two distinct labels. Fine-tuning needs at least five training messages per label because each message is paired with four others of the same class.

### Python

Use the project environment with `uv run python`, or install the project into an active environment with `python -m pip install .`. After installation, the three console commands also work without the `uv run` prefix.

```python
from vectorlab import Classifier, read_csv

model = Classifier.fit_dataset(read_csv("examples/issues.csv"), model="tfidf")
model.save("models/word-model")

loaded = Classifier.load("models/word-model")
print(loaded.predict("The login button stopped working"))
print(loaded.predict_many(["How do I export?", "Please add a new theme"]))
```

For data already in memory, pass parallel sequences to `Classifier.fit(texts, labels, model="frozen")`. Both fit methods accept `classifier`, `neighbors`, `regularization_c`, `seed`, `epochs`, `learning_rate` and `threshold`. Saved models use JSON, NumPy and, for MiniLM, local tokenizer files and safetensors. Loading a complete bundle needs no network access. Use the same package version for training and inference.

## Compare models before choosing one

**Browser** — Open the **NLU++ Banking** menu, choose a CSV, then click **Run experiment**. The legend, confusion matrix, scores and examples use your labels. Set the review threshold or change representations in **Advanced settings**. Click **Save model** to export the displayed model to `models/`. It uses the experiment's training subset. Use `vectorlab train` to fit the full training file once you have chosen your settings.

**Command line** — Omit `--data` to use banking. With a CSV, the experiment automatically adapts the training and validation sizes.

```sh
uv run experiment
uv run experiment --data examples/issues.csv
uv run experiment --data examples/issues.csv --models tfidf frozen --examples-per-class 5
```

Custom experiments require at least two distinct messages per label. They reserve a fixed validation sample with at least one message per label, then draw a balanced training sample. Changing the training seed keeps validation fixed. Small samples automatically skip fine-tuning unless you explicitly request it. Keep an independent test file for final evaluation.

Each manual run writes settings, row IDs, label names, validation predictions and metrics to `runs/<timestamp>/`. Comparing both MiniLM variants also produces `comparison.csv`, which identifies fixes and regressions. Pass the saved `config.json` to `experiment --config` and supply the same CSV with `--data` to replay a run. The lab checks the ordered, cleaned records against the saved dataset fingerprint. Reload the CSV after restarting the server to reuse its settings from history.

## Decide when to request review

By default, every message receives a label. A threshold between 0 and 1 flags scores **below** the cutoff. The result then contains `"review": true`, a null `label`, and the best guess in `suggestion`. Set `--threshold` during training to save a default or override it at prediction and evaluation time. The same option is available in Python.

The [separate issue evaluation file](examples/issues-test.csv) contains 18 supported examples and six labeled `other`. The latter represent requests outside the three trained labels. The following cutoff illustrates the tradeoff.

```sh
uv run vectorlab evaluate --model models/issues --data examples/issues-test.csv --unknown-label other --threshold 0.60
```

| Metric | What it measures |
| --- | --- |
| `accuracy`, `macro_f1` | Top suggestion on all supported examples, before review |
| `coverage` | Fraction of all messages accepted automatically |
| `accepted_accuracy` | Accuracy among accepted messages, counting accepted unsupported messages as mistakes. Null when none are accepted |
| `unsupported_acceptance_rate` | Fraction of unsupported messages accepted. Null when none were supplied |

The frozen example accepted only 3 of 24 messages at 0.60. All three were correct. A different model can give a high score to an unrelated request. Select a cutoff on separate validation data with representative unsupported examples, then measure it on untouched test data. The included issue files are small, hand-written examples for exercising the workflow.

## Benchmarks

Both experiments train on 32 examples per label with logistic regression and report mean **macro F1** over seeds 7, 13 and 42. Each row uses the same test messages across seeds.

| Train → test | Test messages | TF-IDF | Frozen MiniLM | Fine-tuned MiniLM |
| --- | ---: | ---: | ---: | ---: |
| Banking → hotel requests, four actions | 302 | 0.6866 | 0.8946 | 0.9251 |
| Amazon → Yelp reviews, two sentiments | 996 | 0.6230 | 0.8295 | 0.8612 |

```sh
uv run --script experiments/nlupp.py
uv run examples/sentiment.py
```

The [banking pilot](BANKING.md#original-pilot--a-small-cross-domain-experiment) restricts the 1,009 hotel requests to messages with exactly one of four target tags and deduplicates them. The [sentiment script](examples/sentiment.py) verifies the downloaded archive, deduplicates by case and whitespace, and excludes potential training matches from the Yelp test set. For an offline run with MiniLM cached, pass the original zip with `--archive`. These results describe the selected tasks. They do not estimate accuracy on arbitrary messages or the ability to reject unfamiliar requests.

## Limits and local data

- The toolkit targets short, single-label text. MiniLM uses the first 128 tokens including special tokens. Test on representative examples before relying on predictions.
- The browser accepts CSV files up to 1 MiB with up to 50 labels, 100 characters per label and 500 characters per message. The map uses at most 500 training and 200 validation messages. Larger experiments can use the CLI.
- The lab listens on loopback and keeps one uploaded dataset in memory. Typed predictions stay out of reports. **Reports contain validation text**. Models can retain vocabulary, learned weights or training vectors. Keep sensitive inputs, reports and models private. The default `data/`, `runs/`, `models/` and `.lab-cache/` directories are ignored by Git.

## Tests and packaging

```sh
uv sync --locked
uv run pytest -q
uv build
```

The tests run offline after dependency installation. They use synthetic data, the bundled examples and a tiny local BERT. The [GitHub workflow](.github/workflows/ci.yml) also checks formatting, builds distributions, installs the wheel and runs the CLI outside the checkout.

## Credits and licenses

VectorLab's code and original issue examples use the [MIT license](LICENSE). The following components and datasets have their own terms.

- [NLU++](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/nlupp) by PolyAI, [Casanueva et al. (2022)](https://aclanthology.org/2022.findings-naacl.154/), [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE). The demo filters, renames and deduplicates selected intents.
- [Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) by Dimitrios Kotzias (2015), UCI Machine Learning Repository, [DOI 10.24432/C57604](https://doi.org/10.24432/C57604), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See Kotzias et al., *From Group to Individual Labels Using Deep Features*, KDD 2015.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by Sentence Transformers, Apache-2.0. The paired training approach is inspired by [SetFit](https://huggingface.co/docs/setfit/en/conceptual_guides/setfit).
- Bundled [Inter font](experiments/static/INTER-LICENSE.txt) and [Lucide icons](experiments/static/LUCIDE-LICENSE.txt).
