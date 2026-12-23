import { $, icon, state, names, api, modal, notify, error, esc, setLabels } from './ui.js';
import { resetMap } from './map.js';
import { analyze, predict, showHistory } from './analysis.js';

document.querySelectorAll('[data-icon]').forEach((el) => (el.outerHTML = icon(el.dataset.icon)));
const help = {
  examples: [
    'Examples per intent',
    'The lab takes the same number of training messages from each label. With a fixed seed and validation size, larger samples contain the smaller ones. The tuned encoder needs at least five training messages per label.',
  ],
  epochs: [
    'Training epochs',
    'One epoch is one pass over all the sampled pairs. Each batch of 16 pairs updates the encoder once. More passes let MiniLM practice the same examples again. Watch the training loss, then check if that practice also improves validation accuracy.',
  ],
  rate: [
    'Learning rate',
    'This controls the size of the updates to the encoder during fine-tuning. Small values make gradual adjustments. Larger steps can change the model faster, but can also erase useful patterns.',
  ],
  classifier: [
    'How is the label chosen?',
    'Logistic regression learns a weight for each feature and label. K-nearest neighbors lets the closest training messages vote, with closer examples carrying more weight. Change just this setting to compare two ways to read the same embeddings.',
  ],
  map: [
    'Reading the embedding space',
    'Each dot is a real message, colored by its expected intent. Lighter dots are training data. Solid dots are validation data, and rings flag validation errors. Click any point to inspect it.',
    't-SNE squeezes many dimensions into two. It tries to preserve nearby groups. Compare which messages cluster together across models. The axes, overall orientation and distances between separate groups have no fixed meaning. The map layout is fitted separately for each view and never used to classify messages.',
  ],
};
document.querySelectorAll('[data-help]').forEach(
  (b) =>
    (b.onclick = () => {
      const [title, ...p] = help[b.dataset.help];
      modal(title, p.map((t) => '<p>' + t + '</p>').join(''));
    }),
);
$('close').onclick = () => $('dialog').close();
$('dialog').onclick = (e) => {
  if (e.target === $('dialog')) $('dialog').close();
};
$('guide').onclick = () =>
  modal(
    'A first experiment',
    `
  <h3>1. Choose data and representations</h3><p>Use the dataset menu to load a CSV or explore the banking demo. Compare TF-IDF (weighted words), Frozen (pretrained MiniLM) and Fine-tuned (MiniLM trained on pairs). The same message can have different neighbors in each view.</p>
  <h3>2. Inspect a dot</h3><p>Each color is an expected intent. Click a dot to compare its predicted label and closest training messages. Rings show validation mistakes. Drag the map to pan and use + to zoom.</p>
  <h3>3. Change one setting</h3><p>Vary the examples per label. Keep the seed and validation size fixed. Click Run experiment each time and compare the results in Run history.</p>
  <h3>4. Look for surprises</h3><p>Try your own message, then click a prediction for the full score breakdown. Scroll down to find mistakes, inspect the confusion matrix or see training loss. Accuracy counts correct messages. Macro F1 balances precision and recall equally across intents.</p>
  <h3>What stays here?</h3><p>Reports in runs/ include validation text. Typed predictions stay out of training and reports. Use Save model to keep the selected representation in models/. Restarting loads the banking demo.</p>`,
  );

let draft = null;
let upload = null;
let bankingLabels = [];
const selectedData = (config) =>
  config.dataset_id === 'banking'
    ? { config: state.defaults, title: 'NLU++ Banking', labels: bankingLabels }
    : upload?.config.dataset_id === config.dataset_id
      ? upload
      : null;

$('dataset').onclick = () => {
  const r = state.result;
  modal(
    'Choose a dataset',
    `
    <h3>Your CSV</h3>
    <p>Choose a UTF-8 file with <code>text,label</code> columns and at least two distinct messages per label.</p>
    <p class="tiny">Up to 1 MiB, 50 labels and 500 characters per message. Files stay on this computer. Local reports include validation text.</p>
    <input type="file" accept=".csv,text/csv" id="csv" aria-label="Labeled CSV" />
    <p id="file-error" class="bad" role="alert"></p>
    ${upload ? `<button id="use-csv" class="link">Use ${esc(upload.title)} · ${upload.total} messages</button>` : ''}
    <h3>NLU++ Banking</h3>
    <p>PolyAI’s demo includes 705 messages about cancellations, changes, new requests and problems. The pilot test set stays separate.</p>
    <button class="link" id="use-banking">Use banking demo</button>
    ${
      r
        ? `<h3>Displayed experiment · ${esc(r.dataset)}</h3>
      <p>${r.points.length - r.config.validation_size} training · ${r.config.validation_size} validation · ${r.test_count} reserved test · ${r.total - r.points.length - r.test_count} unused</p>`
        : ''
    }`,
  );
  function choose(config) {
    load(config);
    error('');
    $('dialog').close();
    notify('Data selected. Run the experiment to update the charts.');
  }
  $('use-banking').onclick = () => choose(state.defaults);
  if (upload) $('use-csv').onclick = () => choose(upload.config);
  $('csv').onchange = async (event) => {
    const input = event.target,
      file = input.files[0];
    if (!file) return;
    input.disabled = true;
    try {
      if (file.size > 1024 * 1024) throw new Error('Choose a CSV of at most 1 MiB.');
      const csv = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
      const info = await api('dataset', { csv, name: file.name });
      if (!input.isConnected || !$('dialog').open) return;
      upload = info;
      choose(info.config);
    } catch (err) {
      if (input.isConnected) $('file-error').textContent = err.message;
      input.disabled = false;
      input.value = '';
    }
  };
};

$('export').onclick = async () => {
  const model = state.layer;
  $('export').disabled = true;
  try {
    const { path } = await api('export', { model, version: state.result.version });
    modal(
      'Model saved',
      `<p>Saved the displayed ${names[model]} classifier for ${esc(state.result.dataset)}. It includes the training subset and review settings used for this experiment.</p>
      <h3>Classify a message</h3><pre>uv run vectorlab predict --model ${esc(path)} "Your message"</pre>
      <p class="tiny">Keep this folder private if the training data is sensitive.</p>`,
    );
  } catch (err) {
    error(err.message);
  } finally {
    $('export').disabled = state.busy;
  }
};
function settings() {
  return {
    ...draft,
    examples_per_class: +$('examples').value,
    epochs: +$('epochs').value,
    learning_rate: +$('rate').value,
    classifier: $('classifier').value,
  };
}
function setSelect(id, value) {
  if (!Array.from($(id).options).some((o) => o.value === String(value)))
    $(id).add(new Option(value, value));
  $(id).value = value;
}
function load(config) {
  const data = selectedData(config);
  if (!data) {
    notify('Select the original CSV in the dataset menu before loading these settings.');
    return false;
  }
  draft = structuredClone(config);
  $('dataset-name').textContent = data.title;
  $('examples').max =
    data.limits?.[config.validation_size] ?? Math.max(64, config.examples_per_class);
  $('examples').min = config.models.includes('tuned') ? 5 : 1;
  $('examples').value = config.examples_per_class;
  $('epochs').value = config.epochs;
  setSelect('rate', config.learning_rate);
  $('classifier').value = config.classifier;
  updateForm();
  return true;
}
function updateForm() {
  if (!draft) return;
  const config = settings();
  for (const [id, out] of [
    ['examples', 'example-value'],
    ['epochs', 'epoch-value'],
  ]) {
    const input = $(id);
    $(out).value = input.value;
    input.style.setProperty(
      '--pos',
      ((input.value - input.min) / Math.max(1, input.max - input.min)) * 100 + '%',
    );
  }
  $('min-examples').textContent = $('examples').min;
  $('max-examples').textContent = $('examples').max;
  const tuned = config.models.includes('tuned');
  const count = selectedData(config)?.labels.length * config.examples_per_class;
  $('samples').textContent = count + ' messages';
  $('steps').textContent = tuned ? Math.ceil(count / 2) * config.epochs + ' updates' : 'Off';
  $('epochs').disabled = $('rate').disabled = !tuned;
  $('epoch-group').classList.toggle('disabled', !tuned);
  $('rate-group').classList.toggle('disabled', !tuned);
  const result = state.result;
  const changed =
    result &&
    Object.keys(config).some((k) => JSON.stringify(config[k]) !== JSON.stringify(result.config[k]));
  $('changes').hidden = !changed || state.busy;
  if (changed)
    $('changes').textContent =
      `The charts still show ${result.dataset} with ${result.config.examples_per_class} examples per label. Run the experiment to update them.`;
}
$('fields').oninput = updateForm;
$('reset').onclick = () => {
  load(selectedData(draft)?.config || state.defaults);
  error('');
  notify('Default settings restored');
};
$('advanced').onclick = () => {
  const c = settings(),
    data = selectedData(c),
    count = data.labels.length,
    knn = c.classifier === 'knn';
  modal(
    'Advanced settings',
    `<form id="options">
    <h3>Representations to compare</h3><div class="checkboxes">${Object.entries(names)
      .map(
        ([k, v]) =>
          `<label><input type="checkbox" value="${k}" ${c.models.includes(k) ? 'checked' : ''}>${v}</label>`,
      )
      .join('')}</div>
    <div class="row">
      <label>Training seed<input class="number" id="seed" type="number" required min="0" max="4294967295" value="${c.seed}"></label>
      <label>Validation size<input class="number" id="size" type="number" required min="${data.total ? count : 20}" max="${data.total ? Math.min(200, data.total - count) : 200}" value="${c.validation_size}"></label>
    </div>
    <p class="tiny">The seed changes which training examples are sampled. Keep the validation size fixed to compare the same messages.</p>
    <div class="row">${
      knn
        ? `<label>Neighbors (k)<input class="number" type="number" required min="1" max="${count * c.examples_per_class}" id="param" value="${c.neighbors}"></label>`
        : `<label>Logistic regression C<input class="number" type="number" required min="0.001" max="1000" step="any" id="param" value="${c.regularization_c}"></label>`
    }</div>
    <p class="tiny">${knn ? 'How many nearby training messages vote on each prediction.' : 'Smaller C keeps learned weights smaller. Larger C lets the classifier fit training examples more closely.'}</p>
    <div class="row"><label>Review threshold<input class="number" id="threshold" type="number" required min="0" max="1" step="any" value="${c.threshold}"></label></div>
    <p class="tiny">Flag predictions below this score for review. Zero accepts every prediction. Scores can be high for unrelated messages.</p>
    <p class="bad" id="invalid"></p><button class="primary">Apply settings</button></form>`,
  );
  $('options').onsubmit = (e) => {
    e.preventDefault();
    const models = Array.from($('options').querySelectorAll(':checked'), (b) => b.value);
    if (!models.length) {
      $('invalid').textContent = 'Choose at least one representation.';
      return;
    }
    const size = +$('size').value;
    const perLabel = Math.min(c.examples_per_class, data.limits?.[size] ?? c.examples_per_class);
    if (models.includes('tuned') && perLabel < 5) {
      $('invalid').textContent =
        'Fine-tuning needs at least 5 training messages per label. Reduce validation or deselect Fine-tuned.';
      return;
    }
    if (knn && +$('param').value > perLabel * count) {
      $('invalid').textContent = `This split allows at most ${perLabel * count} neighbors.`;
      return;
    }
    load({
      ...c,
      models,
      seed: +$('seed').value,
      validation_size: size,
      examples_per_class: perLabel,
      threshold: +$('threshold').value,
      [knn ? 'neighbors' : 'regularization_c']: +$('param').value,
    });
    if (perLabel < c.examples_per_class)
      notify(`Training reduced to ${perLabel} per label to fit the validation split.`);
    $('dialog').close();
  };
};
function route() {
  const isHistory = location.hash === '#history';
  $('history').hidden = !isHistory;
  $('playground').hidden = isHistory;
  $('home-link').classList.toggle('active', !isHistory);
  $('history-link').classList.toggle('active', isHistory);
  if (isHistory)
    showHistory((c) => {
      if (state.busy) return notify('Wait until the experiment finishes.');
      location.hash = '#playground';
      if (!load(c)) return;
      notify('Settings loaded. Run to train with these values.');
    });
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);
$('refresh').onclick = route;
route();
function layer(m, keepSelection = true) {
  state.layer = m;
  $('layers').innerHTML = Object.keys(state.result.maps)
    .map(
      (k) =>
        `<button data-layer="${k}" class="${m === k ? 'active' : ''}" aria-pressed="${m === k}">${names[k]}</button>`,
    )
    .join('');
  resetMap(keepSelection);
  analyze();
}
$('layers').onclick = (e) => {
  if (e.target.dataset.layer) layer(e.target.dataset.layer);
};
$('performance').onclick = (e) => {
  const b = e.target.closest('[data-metric-layer]');
  if (b) {
    layer(b.dataset.metricLayer);
    $('map-card').scrollIntoView({ block: 'nearest' });
  }
};

let timer,
  requestId = 0;
function busy(on) {
  state.busy = on;
  $('progress').hidden = !on;
  $('run').disabled = $('fields').disabled = $('reset').disabled = on;
  $('dataset').disabled = on || !state.defaults;
  $('export').disabled = on || !state.result;
  $('run').innerHTML = on ? 'Running…' : icon('play') + 'Run experiment';
  $('status-dot').className = on ? 'busy' : '';
  $('status-text').textContent = on ? 'Training locally' : 'Local CPU';
  updateForm();
}
async function poll(supplied) {
  const request = ++requestId;
  clearTimeout(timer);
  try {
    const s = supplied || (await api('status'));
    if (request !== requestId) return;
    state.defaults = s.defaults;
    bankingLabels = s.banking_labels;
    upload = s.upload;
    if (!draft) load(s.settings || s.defaults);
    busy(s.busy);
    if (s.busy) {
      $('stage').textContent = s.stage;
      $('percent').textContent = Math.floor(s.percent) + '%';
      $('progress-fill').style.width = s.percent + '%';
      $('progress-info').textContent = s.losses.length
        ? 'Latest batch loss · ' + s.losses.at(-1).toFixed(3)
        : 'Running on this computer';
      timer = setTimeout(poll, 450);
    } else {
      $('stop').disabled = false;
      error(s.error || '');
      if (s.version && s.version !== state.result?.version) {
        const r = await api('result');
        if (request !== requestId) return;
        if (r.config.dataset_id !== state.result?.config.dataset_id) {
          $('message').value =
            r.config.dataset_id === 'banking'
              ? 'Can I cancel my bank transfer?'
              : r.points.find((p) => !p.train).text;
        }
        state.result = r;
        setLabels(r);
        $('export').disabled = false;
        $('credit').textContent =
          r.config.dataset_id === 'banking' ? 'NLU++ by PolyAI · CC BY 4.0' : r.dataset;
        load(r.config);
        $('search').value = '';
        layer(Object.keys(r.maps).at(-1), false);
        predict();
        if (r.run_id) notify('Experiment saved to run history');
        if (location.hash === '#history') route();
      }
    }
  } catch (e) {
    busy(false);
    $('status-dot').className = 'offline';
    $('status-text').textContent = 'Offline';
    error('Cannot reach the local lab. Start it with uv run lab. ' + e.message);
    timer = setTimeout(poll, 4000);
  }
}
$('form').onsubmit = async (e) => {
  e.preventDefault();
  if (state.busy || !draft) return;
  busy(true);
  error('');
  $('stage').textContent = 'Starting';
  $('percent').textContent = '';
  $('progress-fill').style.width = '0';
  try {
    await poll(await api('train', settings()));
  } catch (err) {
    busy(false);
    error(err.message);
  }
};
$('stop').onclick = async () => {
  $('stop').disabled = true;
  try {
    await api('cancel', {});
  } catch (err) {
    error(err.message);
  }
};
poll();
