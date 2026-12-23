# Can a classifier learn the action behind a message?

This walkthrough covers the default [VectorLab](README.md) demo. Start with a support inbox. Someone writes **“I need to cancel my hotel booking.”** Which message should count as similar?

- “I need to change my hotel booking.” Both concern the same thing.
- “Please cancel my bank transfer.” Both ask for the same action.

A hotel search engine might prefer the first match. A classifier that routes cancellations should prefer the second. Your labels define which distinction matters. The experiment here asks whether learning that distinction in banking helps on hotel requests.

## Start here · VectorLab

Run the local website from this folder with [uv](https://docs.astral.sh/uv/).

```sh
uv run lab
```

Open [VectorLab on this computer](http://127.0.0.1:8765/). The server prepares the default models on the CPU and keeps them in memory while it runs. Stop the server with Ctrl+C. To use a different port, run `uv run lab --port 8766`.

### Follow one message

1. Scroll to **Predictions**, search for `513` and click the stolen-card message. The dot's color is the expected label. A ring marks a wrong validation answer. Training points are lighter.
2. Switch between **Frozen** and **Fine-tuned** with the message selected. Compare the class scores, then click **Neighbors**. Which training messages now look most similar? The neighbor list uses the full vectors. The t-SNE map compresses them to two dimensions for display. Each map has its own orientation and scale, so focus on which points group together.
3. In **Try a message**, enter your own wording. Click a model's answer to see its other scores. Even an unrelated message gets one of the four labels. These estimates can be overconfident.

### Change one part of the stack

| Question | Experiment | What to inspect |
| --- | --- | --- |
| Does more data help? | Run with 8 examples per intent and again with 32. Keep the seed and validation size fixed. | Filter predictions to fixes or regressions. Click a confusion matrix cell to inspect its messages. |
| What does the classifier add? | Keep the same training sample and change logistic regression to K-nearest neighbors. | The map stays the same. Compare the predictions from learned weights with votes from similar messages. |
| Is more training better? | Increase epochs from 1 to 2. | Look at training loss, then validation accuracy. Lower loss on training pairs can still come with more mistakes on new messages. |

**Advanced settings** controls the training seed, validation size, representations and classifier settings. Settings apply when you click **Run experiment**. Only the tuned encoder uses epochs and learning rate. The startup preview does not create a report. Each completed manual run adds the usual files plus per-batch `loss.json` to `runs/`. **Run history** reads both browser and CLI reports. Use **Inspect** to see mistakes or **Use settings** to load a past configuration for retraining.

The server binds to the loopback address. The first use downloads the public dataset and model if needed. Browser runs cache the dataset under `.lab-cache/` and reuse the local Hugging Face checkpoint. The interface uses local fonts and icons. Typed examples stay on your computer and are excluded from training and saved reports. Use **Save model** to export the selected classifier before restarting. Without an export, restarting discards the live models.

For the code path, start at [`train()` in lab.py](experiments/lab.py). It calls [the shared encoders and classifier](experiments/workbench.py), computes the map and neighbors, and uses the same validation reports as the CLI. [server.py](experiments/server.py) runs one experiment at a time. The [browser code](experiments/static/) uses HTML, CSS, SVG and JavaScript with no frontend build step.

## Command line · Run one experiment

From this folder, run the following with [uv](https://docs.astral.sh/uv/). It sets up the Python environment on the first run. The public NLU++ archive is cached in `.lab-cache/` on first use. The embedding models also need MiniLM, which Hugging Face caches locally.

```sh
uv run experiment
```

The command prints how many of the same 100 banking messages each model got right. Open **`comparison.csv`** in the new `runs/<timestamp>/` directory. Filter the `outcome` column to `fixed` or `regressed` to see where fine-tuning helped or hurt. Use `both_wrong` to find messages worth debugging.

### First exercise · How much training data helps?

Keep everything else the same and change one argument.

```sh
uv run experiment --examples-per-class 8
```

The default is 32 examples for each of four labels. The smaller run uses eight per label, all drawn from the larger sample. With the default seed of 7, these were the counts on this machine.

| Examples per label | Total training messages | TF-IDF correct | Frozen correct | Tuned correct |
| --- | ---: | ---: | ---: | ---: |
| 8 | 32 | 64/100 | 76/100 | 79/100 |
| 32 | 128 | 77/100 | 87/100 | 94/100 |

Find **`row_id` 513** in both comparison files. The customer wants to block a stolen card. The dataset groups freezing a card under `cancel`. Both MiniLM versions answered `problem` in the smaller run. With more examples, the tuned model picked `cancel`. Open `predictions.csv` for that ID and look at its two scores. The winning score of 0.419 was only slightly ahead of 0.392. A correct answer can be a close call.

These results describe one training sample. Try `--seed 13` to check how much the answers depend on which examples were chosen. Keep the validation size fixed for a fair comparison. More training messages also produce more training pairs per epoch.

### Read the code like a program

Start with [`run()` in workbench.py](experiments/workbench.py). Each step passes ordinary Python objects to the next.

1. **Settings** — [`load_config()`](experiments/config.py) reads [the packaged default settings](experiments/default.toml) into a dictionary. Explicit command-line arguments override individual keys. A `Config` object checks the values before any data download.
2. **Row numbers** — [`make_split()`](experiments/data.py) returns three arrays of indices into the cleaned banking messages. It reserves the pilot's 141 test rows first, then sets aside 100 validation rows in roughly the original label proportions. Only the remaining rows can enter training. With the defaults, 128 are used and 336 stay unused. The banking demo never scores the test rows or loads hotel messages.
3. **Training** — [`representations()`](experiments/workbench.py) uses `yield` to hand the loop one set of numeric features at a time. Each time through the loop, `.fit()` builds a fresh classifier on training rows. The frozen encoder is measured before [`tune()`](experiments/nlupp.py) changes its weights.
4. **Prediction logging** — [`evaluate()`](experiments/report.py) asks the classifier to score validation messages. It compares each guess to the expected label. [`save_run()`](experiments/report.py) writes the results under a new UTC timestamp so previous runs stay available.

| Output | What to look for |
| --- | --- |
| `config.json` | The settings after overrides. Pass this file to `--config` to repeat the run. |
| `splits.json` | Data revision and exact training, validation and reserved test IDs. IDs are indices into the filtered, deduplicated banking dataset. |
| `predictions.csv` | One row per validation message per model, including text, expected label, guess, correctness and top two scores. Scores are model estimates and may be overconfident. |
| `comparison.csv` | One row per message comparing frozen and tuned predictions. Written when both are selected. |
| `metrics.json` | Correct counts, accuracy and macro F1 per model, plus counts of fixes and regressions when available. |

### Useful commands

```sh
uv run experiment --help
uv run experiment --models tfidf
uv run experiment --models frozen tuned --epochs 2
uv run experiment --config configs/default.toml --seed 13
uv run pytest -q
```

An epoch is one pass over the training pairs. The tuned model needs at least five examples per label because each message is paired with four others of the same class. The tests use synthetic inputs and run offline once dependencies are installed. The experiment command keeps reports locally and discards trained weights on exit. See the [training guide](README.md#train-a-reusable-classifier) for persistent models. The original pilot below is a separate benchmark that evaluates test data.

## What gets trained?

1. **The encoder** converts a message into a list of numbers called an embedding. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) produces 384 numbers. We can compare two embeddings by the angle between them. Higher cosine similarity means the vectors point in more nearly the same direction.
2. **The classifier** learns how to score each label from those numbers. Here it's [logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). For each label it learns 384 weights and a bias from your examples. The highest score wins. Training just this part leaves the encoder *frozen*.
3. **Contrastive fine-tuning** updates the encoder itself. We sample pairs of banking messages and reward high similarity for matching actions and lower similarity for different actions. Then we re-embed the training texts and fit a fresh classifier. This is the two-stage idea behind [SetFit](https://huggingface.co/docs/setfit/en/conceptual_guides/setfit).

The classifier uses the full vector. It can predict the right action even when the most similar example has a different label. Inspecting a few pairs helps explain what changed in the encoder. Scoring unseen messages tells you whether it helped the task.

## Where this is useful

Look for a recurring decision with a small, reasonably stable set of outcomes. You should be able to read a message and assign the label without looking up facts elsewhere.

| Problem | What to predict | A revealing test |
| --- | --- | --- |
| Support routing | Create, change, cancel or report a problem | A new industry with different nouns |
| Engineering triage | Bug, feature request or question | A repository with different issue templates |
| Product feedback | Does this user need an explanation? | Indirect complaints without a question mark |
| Search or recommendations | Is this result relevant to this query? | A new set of queries and products. Encode both sides and learn from labeled pairs. |

For a literal error code, try a lookup first. For “Has my payment cleared?”, the text can identify a status inquiry. Only account records can supply the answer. For several requests in one message, allow multiple labels or ask for review.

## Original pilot · A small cross-domain experiment

Run [the standalone pilot](experiments/nlupp.py) from this directory with [uv](https://docs.astral.sh/uv/). It uses the CPU, fetches the public data and model, and prints results. Dependencies and model weights are cached outside this folder. No trained model is saved.

```sh
uv run --script experiments/nlupp.py
```

I used [PolyAI's NLU++](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/nlupp/README.md) from [Casanueva et al. (2022)](https://aclanthology.org/2022.findings-naacl.154/), released under [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE). The original 3,080 messages can have multiple labels. This pilot uses a custom subset, with four short names for [the original tags](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/nlupp/data/ontology.json).

| Short name | Original tag | Banking | Hotels |
| --- | --- | ---: | ---: |
| Cancel | `cancel_close_leave_freeze` | 101 | 32 |
| Change | `change` | 108 | 83 |
| Create | `make_open_apply_setup_get_activate` | 226 | 146 |
| Problem | `wrong_notworking_notshowing` | 270 | 41 |

Keep messages that have exactly one of these four tags, then remove repeated texts within each domain after normalizing case, punctuation and whitespace. Only the text goes into the model. The domain determines the split. The tags supply the answers.

- Hold out 141 of the 705 banking examples, stratified by label. From the rest, draw 32 per label for 128 training examples. Train on banking alone.
- Use the same 128 examples for each method. TF-IDF counts and weights words and adjacent word pairs. The frozen and fine-tuned runs start from the same MiniLM checkpoint. Only fine-tuning uses pairs, with four matches and four mismatches per training text.
- Test on the same held-out banking messages and all 302 eligible hotel messages. Repeat with seeds 7, 13 and 42. [Macro F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html) balances precision and recall per label, then averages the four scores equally. Higher is better.

| Representation + logistic regression | Banking, mean F1 | Hotels, mean F1 | Hotels, range across runs |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.731 | 0.687 | 0.676–0.693 |
| Frozen MiniLM | 0.906 | 0.895 | 0.886–0.900 |
| Fine-tuned MiniLM | 0.923 | 0.925 | 0.918–0.929 |

**Most of the lift came from the pretrained encoder.** Fine-tuning improved hotel macro F1 in all three runs, though it hurt the banking score in one. These runs reuse the same tests, so their spread measures sensitivity to training randomness. This is an exploratory result on one domain pair.

**The main limitation is coverage.** Only 303 of 1,009 raw hotel messages had exactly one of the chosen tags. Deduplication left 302. A four-way classifier always chooses one, even for “What's the Wi-Fi password?” It also makes mistakes within scope. In the first run, both MiniLM classifiers read “Please call off my reservation” as *create*. These handwritten examples are separate from the benchmark.

## Other open datasets worth trying

| Dataset and published license | What you get | What to try |
| --- | --- | --- |
| [CLINC150](https://github.com/clinc/oos-eval) · [CC BY 3.0](https://github.com/clinc/oos-eval/blob/master/LICENSE) | 150 intents, 22,500 supported requests and 1,200 unsupported ones in `data_full.json` | Learn when to defer. Set the threshold on validation data and measure how many unsupported requests slip through on test. The prompts are crowdsourced and single-intent. |
| [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) · CC BY 4.0 | 13,083 requests across 77 closely related intents | Separate a request for a refund from a missing refund. Inspect the most confused pairs on validation data. The official test measures new phrasings within banking. |
| [App review explanation needs](https://zenodo.org/records/20359757) · CC BY 4.0 | 5,004 annotated reviews with explicit, implicit or absent explanation needs | Build a queue for documentation gaps. Start with the gold labels, then check recall on implied requests. Keep the candidate pools out of evaluation. |
| [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) · CC BY 4.0 | 1,000 sentences each from Amazon, IMDb and Yelp, split equally between positive and negative | Rotate the held-out website. This is an easy transfer exercise, with little evidence about neutral or mixed reviews. |
| [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) · CC BY 4.0 | 60 assistant intents in 52 languages | Try a multilingual encoder. Train on English and test on a second language. Keep all translations of an utterance ID in the same partition. |

## Further experiments

1. **Audit mistakes.** Use the workbench's comparison file to group errors. Separate ambiguous cases from missed paraphrases and check whether the same mistakes recur across seeds.
2. **Evaluate the review threshold.** Bring back messages with zero or multiple target tags. Label them as unsupported in a separate evaluation file and use `vectorlab evaluate --unknown-label other`. Use validation data to pick a threshold for handing uncertain requests to a person. Track the fraction routed, accuracy among routed messages and the fraction of unsupported messages routed incorrectly. Scores can be high on unfamiliar inputs.
3. **Test actual reuse.** Write a small independent set of subscription or delivery requests before making more changes. Include negations, near misses and multiple actions. Evaluate the existing model unchanged, then compare against refitting just the classifier with a few examples from the new domain. Keep those examples out of the new test set.

The most useful deliverable is a routing suggestion with a review option. A new product can often reuse the training and evaluation code. Reusing the trained classifier depends on whether the labels have the same meaning there.
