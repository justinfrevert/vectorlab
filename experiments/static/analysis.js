import {
  $,
  labels,
  colors,
  tag,
  names,
  state,
  esc,
  icon,
  percent,
  api,
  notify,
  modal,
} from './ui.js';
import { resetMap, inspect } from './map.js';

let page = 0,
  activeFilter = '',
  lastText = '',
  seq = 0;
const available = () => Object.keys(state.result.maps);
const getPred = (layer, i) => state.result.maps[layer].details[i].predicted;
const rows = () => state.result.points.map((p, i) => ({ ...p, i })).filter((p) => !p.train);
const correct = (layer, p) => getPred(layer, p.i) === p.label;
function outcome(p) {
  const a = correct('frozen', p),
    b = correct('tuned', p);
  return a ? (b ? 'both_correct' : 'regressed') : b ? 'fixed' : 'both_wrong';
}
export function performance() {
  const key = $('metric').value,
    metrics = state.result.metrics;
  const delta = metrics.tuned && metrics.frozen ? metrics.tuned[key] - metrics.frozen[key] : null;
  const active = metrics[state.layer];
  const review = state.result.config.threshold
    ? `<p class="review-summary">${names[state.layer]} flags ${active.reviewed} of ${active.total} for review at ${state.result.config.threshold}. ${active.accepted_accuracy == null ? 'No messages accepted.' : 'Accuracy on accepted messages is ' + percent(active.accepted_accuracy) + '.'}</p>`
    : '';
  const texts = {
    tfidf:
      'Weights individual words and word pairs, using characters for data without word tokens.',
    frozen: 'Uses the original MiniLM embeddings.',
    tuned: 'Uses embeddings adjusted on matching and mismatching pairs.',
  };
  const explanation =
    delta == null
      ? texts[state.layer]
      : delta === 0
        ? 'Both MiniLM models scored the same.'
        : `Fine-tuning ${delta > 0 ? 'improved' : 'reduced'} ${key === 'accuracy' ? 'accuracy' : 'macro F1'} by <strong>${+(Math.abs(delta) * 100).toFixed(1)} percentage points</strong>.`;
  $('performance').innerHTML =
    available()
      .map((m, i) => {
        const value = metrics[m][key];
        return `<button class="bar-row" data-metric-layer="${m}" title="${texts[m]}">
      <span>${names[m]}</span><div class="track"><span style="width:${value * 100}%;background:${{ tfidf: '#bab3fa', frozen: '#9283f8', tuned: '#6450ee' }[m]}"></span></div><strong>${percent(value)}</strong></button>`;
      })
      .join('') +
    `<div class="note">${icon('lightbulb')}<span>${explanation} ${key === 'macro_f1' ? 'Each intent counts equally.' : ''}</span></div>${review}`;
}
$('metric').onchange = () => {
  if (state.result) performance();
};
export async function predict() {
  const text = $('message').value.trim(),
    counter = ++seq;
  if (!text || !state.result) return;
  $('send').disabled = true;
  $('inference').innerHTML = '<span class="tiny">Comparing predictions…</span>';
  try {
    const data = await api('predict', { text, version: state.result.version });
    if (counter !== seq) return;
    lastText = text;
    $('inference').innerHTML = `<div class="predictions">${available()
      .map((m) => {
        const d = data[m];
        return `<button class="guess" data-model="${m}"><span>${names[m]}</span><div class="row">${d.review ? '<b class="review">Review</b>' : tag(d.predicted)} <span class="tiny">${percent(d.scores[d.predicted])}</span></div></button>`;
      })
      .join('')}</div>`;
    $('inference')
      .querySelectorAll('.guess')
      .forEach(
        (b) =>
          (b.onclick = () => {
            const m = b.dataset.model,
              d = data[m];
            modal(
              names[m] + ' prediction',
              `<p>“${esc(text)}”</p>
        ${d.review ? `<p class="review">Review recommended. The top suggestion ${tag(d.predicted)} falls below ${state.result.config.threshold}.</p>` : ''}
        <h3>Classifier scores</h3>${d.scores.map((v, i) => `<div class="score-line"><span>${esc(labels[i])}</span><div class="track"><span style="width:${100 * v}%;background:${colors[i]}"></span></div><span>${percent(v)}</span></div>`).join('')}
        <h3>Nearest training messages</h3><p class="tiny">Compared using cosine similarity. Higher values mean closer vectors.</p>
        ${d.nearest.map((n) => `<div class="neighbor">${esc(state.result.points[n.index].text)}<span>${n.similarity.toFixed(2)}</span></div>`).join('')}
        <p class="tiny">Scores are estimates. Unrelated messages can receive high scores.</p>`,
            );
          }),
      );
  } catch (err) {
    if (counter === seq) $('inference').textContent = err.message;
  } finally {
    if (counter === seq) $('send').disabled = false;
  }
}
$('try').onsubmit = (e) => {
  e.preventDefault();
  predict();
};
$('message').oninput = () => {
  if (lastText !== $('message').value.trim()) {
    seq++;
    $('inference').innerHTML = '<span class="tiny">Press Enter to compare the classifiers.</span>';
    $('send').disabled = !state.result || !$('message').value.trim();
  }
};
const examples = [
  'My payment is still missing.',
  'Please call off my reservation.',
  'Can you move my appointment to Friday?',
  'I need a new savings account.',
  'What is the Wi-Fi password?',
  'Can I cancel my bank transfer?',
];
let example = 0;
$('example').onclick = () => {
  if (!state.result) return;
  const choices =
    state.result.config.dataset_id === 'banking' ? examples : rows().map((r) => r.text);
  $('message').value = choices[example++ % choices.length];
  predict();
};

function table() {
  const search = $('search').value.toLowerCase().trim(),
    filter = $('filter').value;
  const matches = rows().filter((p) => {
    if (!p.text.toLowerCase().includes(search) && String(p.id) !== search.replace('#', ''))
      return false;
    if (filter === 'errors') return !correct(state.layer, p);
    if (filter === 'review') return state.result.maps[state.layer].details[p.i].review;
    if (filter === 'matrix')
      return p.label === activeFilter[0] && getPred(state.layer, p.i) === activeFilter[1];
    return !filter || outcome(p) === filter;
  });
  const end = Math.min(matches.length, (page + 1) * 8);
  if (!end) {
    $('results').innerHTML = '<p class="empty">No matching messages. Try a different filter.</p>';
    return;
  }
  $('results').innerHTML =
    `<div class="table-scroll"><table><thead><tr><th>ID</th><th>Message</th><th>Expected</th>${available()
      .map((m) => `<th>${names[m]}</th>`)
      .join('')}</tr></thead>
  <tbody>${matches
    .slice(page * 8, end)
    .map(
      (p) =>
        `<tr class="interactive" data-row="${p.i}"><td><button class="link">#${p.id}</button></td><td class="text">${esc(p.text)}</td><td>${tag(p.label)}</td>${available()
          .map(
            (m) =>
              `<td class="${correct(m, p) ? '' : 'bad'}">${esc(labels[getPred(m, p.i)])} ${correct(m, p) ? '' : '×'}${state.result.maps[m].details[p.i].review ? ' <span class="review">Review</span>' : ''}</td>`,
          )
          .join('')}</tr>`,
    )
    .join('')}</tbody></table></div>
    <div class="pagination"><span>${page * 8 + 1}–${end} of ${matches.length} messages</span><button class="icon-btn" id="prev" aria-label="Previous page" ${page === 0 ? 'disabled' : ''}>${icon('chevron-left')}</button><button class="icon-btn" id="next" aria-label="Next page" ${end === matches.length ? 'disabled' : ''}>${icon('chevron-right')}</button></div>`;
  $('prev').onclick = () => {
    page--;
    table();
  };
  $('next').onclick = () => {
    page++;
    table();
  };
  $('results')
    .querySelectorAll('[data-row]')
    .forEach(
      (tr) =>
        (tr.onclick = () => {
          resetMap();
          inspect(+tr.dataset.row);
          $('map-card').scrollIntoView({ block: 'center', behavior: 'smooth' });
        }),
    );
}
function matrix() {
  const cells = labels.map(() => labels.map(() => 0));
  rows().forEach((p) => cells[p.label][getPred(state.layer, p.i)]++);
  const best = Math.max(...cells.flat());
  $('matrix').innerHTML =
    `<div class="matrix-grid" style="--classes:${labels.length}"><span></span>${labels.map((l) => `<span>${esc(l)}</span>`).join('')}${cells
      .map(
        (values, i) =>
          `<span>${esc(labels[i])}</span>${values.map((n, j) => `<button data-cell="${i},${j}" aria-label="${esc(labels[i])} predicted as ${esc(labels[j])}: ${n}" ${n ? '' : 'disabled'} style="background:rgba(${i === j ? '98,75,234' : '255,124,82'},${n ? 0.13 + (0.72 * n) / best : 0.045});color:${n / best > 0.68 ? 'white' : '#383854'}">${n}</button>`).join('')}`,
      )
      .join('')}</div>
      <div><h3>${names[state.layer]} predictions</h3><p>Read across a row to see where the expected intent ended up. Purple cells are correct. Orange cells are mistakes.</p><p>Choose a count to inspect the messages.</p></div>`;
  $('matrix')
    .querySelectorAll('[data-cell]')
    .forEach(
      (b) =>
        (b.onclick = () => {
          activeFilter = b.dataset.cell.split(',').map(Number);
          $('filter').querySelector('[value=matrix]')?.remove();
          $('filter').add(
            new Option(labels[activeFilter[0]] + ' → ' + labels[activeFilter[1]], 'matrix'),
          );
          $('filter').value = 'matrix';
          $('search').value = '';
          page = 0;
          table();
          showTab('predictions');
        }),
    );
}
function curve() {
  const data = state.result.losses;
  if (!data.length) {
    $('training').innerHTML = '<p>Include the fine-tuned model to record training loss.</p>';
    return;
  }
  const max = Math.max(...data, 0.01) * 1.05;
  const x = (i) => 54 + (530 * i) / (data.length - 1),
    y = (v) => 183 - (v / max) * 160;
  const path = (vs) => vs.map((v, i) => (i ? 'L' : 'M') + x(i) + ' ' + y(v)).join('');
  const smoothed = data.map((v, i) => {
    const window = data.slice(Math.max(0, i - 7), i + 1);
    return window.reduce((a, b) => a + b, 0) / window.length;
  });
  const avg = (a) => a.reduce((v, s) => v + s, 0) / a.length;
  $('training').innerHTML =
    `<svg role="img" aria-label="Mean squared similarity error by batch" viewBox="0 0 610 225">
  ${[0, 0.25, 0.5, 0.75, 1].map((n) => `<path d="M54 ${y(n * max)}H584" stroke="#e6e7f3"/><text fill="#666d88" font-size="12" x="44" y="${y(n * max) + 4}" text-anchor="end">${(n * max).toFixed(2)}</text>`).join('')}
    <path d="${path(data)}" fill="none" stroke="#c9c3fb" stroke-width="1.5"/><path d="${path(smoothed)}" fill="none" stroke="#6448ed" stroke-width="3" stroke-linejoin="round"/>
    <g font-size="12" fill="#666d88"><text x="54" y="208">1</text><text x="319" text-anchor="middle" y="208">Training batch</text><text x="584" text-anchor="end" y="208">${data.length}</text></g></svg>
    <div><h3>First 8 batches · ${avg(data.slice(0, 8)).toFixed(3)}<br>Last 8 batches · ${avg(data.slice(-8)).toFixed(3)}</h3><p>The pale line shows each batch’s error when matching pairs of sentences. The dark line averages up to eight batches.</p><p>Lower means a closer match to the training labels. Check validation accuracy to see whether that helps new messages.</p></div>`;
}
function showTab(id) {
  for (const tab of $('analysis-tabs').children) {
    const active = tab.dataset.tab === id;
    tab.classList.toggle('active', active);
    $(tab.dataset.tab).hidden = !active;
  }
}
$('analysis-tabs').onclick = (e) => {
  const b = e.target.closest('button');
  if (b) showTab(b.dataset.tab);
};
$('search').oninput = $('filter').onchange = () => {
  if (!state.result) return;
  page = 0;
  table();
};
export function analyze() {
  page = 0;
  const counts = state.result.metrics[state.layer];
  $('val-summary').textContent = `${counts.total} validation messages`;
  $('filter').innerHTML =
    `<option value="">All outcomes</option><option value="errors">${names[state.layer]} errors</option>` +
    (state.result.config.threshold
      ? `<option value="review">${names[state.layer]} review</option>`
      : '') +
    (state.result.maps.tuned && state.result.maps.frozen
      ? '<option value="fixed">Fixed by tuning</option><option value="regressed">Broke after tuning</option><option value="both_wrong">Both wrong</option><option value="both_correct">Both correct</option>'
      : '');
  table();
  matrix();
  curve();
  performance();
}

export async function showHistory(apply) {
  const box = $('history-table');
  try {
    const reports = await api('history');
    if (!reports.length) {
      box.innerHTML = '<div class="empty">Run an experiment to save your first report.</div>';
      return;
    }
    const date = (id) =>
      new Date(
        id.replace(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2}).*$/, '$1-$2-$3T$4:$5:$6Z'),
      ).toLocaleString();
    box.innerHTML = `<div class="table-scroll"><table><thead><tr><th>Local time</th><th>Dataset</th><th>Classifier</th><th>Per label</th><th>Epochs</th><th>Seed</th><th>Validation</th><th>Best accuracy</th><th></th></tr></thead><tbody>${reports
      .map(({ id, config: c, metrics, dataset }, i) => {
        const [m, best] = Object.entries(metrics).sort((a, b) => b[1].accuracy - a[1].accuracy)[0];
        return `<tr><td>${esc(date(id))}</td><td>${esc(dataset)}</td><td>${c.classifier === 'knn' ? 'KNN' : 'Logistic regression'}</td><td>${c.examples_per_class}</td><td>${c.models.includes('tuned') ? c.epochs : '—'}</td><td>${c.seed}</td><td>${c.validation_size}</td><td>${percent(best.accuracy)} · ${names[m]}</td><td><button data-view="${i}" class="link">Inspect</button><button data-load="${i}" class="outline">Use settings ${icon('arrow-right')}</button></td></tr>`;
      })
      .join('')}</tbody></table></div>`;
    box
      .querySelectorAll('[data-load]')
      .forEach((b) => (b.onclick = () => apply(reports[+b.dataset.load].config)));
    box.querySelectorAll('[data-view]').forEach(
      (b) =>
        (b.onclick = async () => {
          try {
            const r = reports[+b.dataset.view],
              csv = await api('history/' + r.id);
            modal(
              'Validation report',
              `<p>${r.config.examples_per_class} examples per intent · Seed ${r.config.seed} · Learning rate ${r.config.learning_rate}</p>
          <p>${Object.entries(r.metrics)
            .map(([k, v]) => names[k] + ' ' + v.correct + '/' + v.total)
            .join(' &nbsp; · &nbsp; ')}</p>
          <h3>Incorrect predictions</h3><div class="table-scroll"><table><thead><tr><th>Model</th><th>Message</th><th>Expected</th><th>Predicted</th><th>Score</th></tr></thead>
          <tbody>${
            csv
              .filter((r) => r.correct === 'False')
              .map(
                (row) =>
                  `<tr><td>${names[row.model]}</td><td class="text">${esc(row.text)}</td><td>${esc(row.expected)}</td><td>${esc(row.predicted)}</td><td>${percent(row.score)}</td></tr>`,
              )
              .join('') || '<tr><td colspan="5">All predictions were correct.</td></tr>'
          }</tbody></table></div>`,
              true,
            );
          } catch (err) {
            notify(err.message);
          }
        }),
    );
  } catch (err) {
    box.textContent = err.message;
  }
}
