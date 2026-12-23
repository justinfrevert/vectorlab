import { $, labels, colors, dark, tag, names, state, esc, icon, percent } from './ui.js';

let detailTab = 'scores';
let zoom = 1,
  panX = 0,
  panY = 0,
  selected = null,
  drag = null,
  plotted = [],
  hiddenLabels = new Set();
const plot = $('plot'),
  svg = $('scatter'),
  tip = $('plot-tip'),
  panel = $('point-card');
const current = () => state.result.maps[state.layer];

function hideTip() {
  tip.hidden = true;
}
function hideDetail() {
  panel.hidden = true;
  selected = null;
}
export function resetMap(keepSelection = false) {
  const previous = keepSelection ? selected : null;
  svg.style.touchAction = 'pan-y';
  hideTip();
  hideDetail();
  zoom = 1;
  panX = panY = 0;
  hiddenLabels.clear();
  $('errors').checked = false;
  $('legend').innerHTML = labels
    .map(
      (name, i) =>
        `<button aria-pressed="true" data-filter="${i}"><span class="key" style="--color:${colors[i]}"></span>${esc(name)}</button>`,
    )
    .join('');
  draw();
  if (previous != null && state.result) inspect(previous);
}
function draw() {
  if (!state.result || !plot.clientWidth) return;
  const w = plot.clientWidth,
    h = plot.clientHeight,
    { coords, details } = current();
  const data = state.result.points;
  const sx = coords.map((d) => d[0]),
    sy = coords.map((d) => d[1]);
  const minX = Math.min(...sx),
    minY = Math.min(...sy);
  const dx = Math.max(...sx) - minX || 1,
    dy = Math.max(...sy) - minY || 1;
  const mx = w < 480 ? 31 : Math.min(82, w * 0.094),
    my = Math.min(53, h * 0.125);
  const radius = (w < 500 ? 4.1 : data.length > 300 ? 4.8 : 5.6) * Math.min(1.45, Math.sqrt(zoom));
  const errorsOnly = $('errors').checked;
  plotted = coords.map(([x, y], i) => {
    const point = data[i],
      wrong = !point.train && details[i].predicted !== point.label;
    return {
      x: w / 2 + panX + zoom * ((x - minX) / dx - 0.5) * (w - 2 * mx),
      y: h / 2 + panY + zoom * ((y - minY) / dy - 0.5) * (h - 2 * my),
      k: point.label,
      i,
      wrong,
      show: !hiddenLabels.has(point.label) && (!errorsOnly || wrong),
    };
  });
  const points = plotted.filter((d) => d.show);
  $('point-count').textContent = `t-SNE  ·  ${points.length} ${errorsOnly ? 'errors' : 'messages'}`;
  const links =
    selected == null
      ? []
      : details[selected].nearest.map(({ index }) => plotted[index]).filter((d) => d.show);
  const neighbors = new Set(links.map((d) => d.i));
  let html = '';
  // A translucent halo follows each group of nearby dots. Only the dots are observations.
  if (!errorsOnly) {
    html +=
      '<defs><filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="16"/></filter></defs>';
    html +=
      '<g filter="url(#glow)" opacity=".13" pointer-events="none">' +
      points
        .map((d) => `<circle cx="${d.x}" cy="${d.y}" r="22" fill="${colors[d.k]}" opacity=".36"/>`)
        .join('') +
      '</g>';
  }
  if (selected != null) {
    const p = plotted[selected];
    html += links
      .map(
        (d) =>
          `<line x1="${p.x}" y1="${p.y}" x2="${d.x}" y2="${d.y}" stroke="#565877" stroke-width="1.2" stroke-dasharray="4 3"/>`,
      )
      .join('');
  }
  // Direct labels only where most of one intent forms a compact group.
  // Reserve empty space around each label, keeping every point clickable.
  if (!errorsOnly && selected == null && w >= 450 && zoom === 1 && !panX && !panY) {
    const median = (a) => a.sort((a, b) => a - b)[Math.floor(a.length / 2)];
    const slots = [];
    labels.forEach((name, k) => {
      const group = points.filter((p) => p.k === k);
      if (!group.length) return;
      const x = median(group.map((p) => p.x)),
        y = median(group.map((p) => p.y));
      const local = group.filter((p) => Math.hypot((p.x - x) / w, (p.y - y) / h) < 0.22);
      if (local.length < group.length * 0.7) return;
      const width = 16 + name.length * 7;
      if (x - width / 2 < 0 || x + width / 2 > w) return;
      const tries = [
        Math.min(...local.map((p) => p.y)) - 24,
        Math.max(...local.map((p) => p.y)) + 24,
      ];
      const ty = tries.find(
        (t) =>
          t > 14 &&
          t < h - 14 &&
          !(x < 174 && t < 42) &&
          ![...points, ...slots].some(
            (p) => Math.abs(p.x - x) < width / 2 + 10 && Math.abs(p.y - t) < 22,
          ),
      );
      if (ty === undefined) return;
      slots.push({ x, y: ty });
      html += `<g pointer-events="none"><rect x="${x - width / 2}" y="${ty - 11}" rx="6" width="${width}" height="22" fill="#fff" fill-opacity=".95" stroke="${colors[k]}" stroke-opacity=".32"/><text text-anchor="middle" x="${x}" y="${ty + 4}" font-size="11.5" font-weight="620" fill="${dark[k]}">${esc(name)}</text></g>`;
    });
  }
  const first = points[0]?.i;
  html += points
    .map((d) => {
      const focused = d.i === selected || neighbors.has(d.i);
      const emphasis = d.i === selected ? radius + 2 : radius;
      const attrs = `cx="${d.x.toFixed(2)}" cy="${d.y.toFixed(2)}"`;
      const ring =
        focused || d.wrong
          ? `<circle ${attrs} r="${emphasis + 2.5}" fill="white" stroke="${focused ? '#292e48' : dark[d.k]}" stroke-width="${focused ? 2 : 1.3}" pointer-events="none"/>`
          : '';
      return `${ring}<circle class="dot" data-index="${d.i}" ${attrs} r="${emphasis}" fill="${colors[d.k]}" fill-opacity="${data[d.i].train ? 0.76 : 0.99}" stroke="white" stroke-width="1" opacity="${selected == null || focused ? 1 : 0.41}" role="button" tabindex="${d.i === first ? 0 : -1}" aria-label="${esc(labels[d.k])}, message ${data[d.i].id}"/>`;
    })
    .join('');
  if (!points.length)
    html += `<text x="50%" y="50%" fill="#616980" font-size="14" text-anchor="middle">${hiddenLabels.size ? 'No messages match these filters' : 'No validation errors'}</text>`;
  svg.innerHTML = html;
}
function showTip(target) {
  const i = Number(target.dataset.index),
    p = state.result.points[i],
    d = plotted[i];
  tip.innerHTML = `<div class="row">${tag(p.label)} <span class="tiny">${p.train ? 'Training' : 'Validation'} · #${p.id}</span></div><p>${esc(p.text)}</p>`;
  tip.hidden = false;
  tip.style.left =
    Math.min(plot.clientWidth - tip.offsetWidth - 8, Math.max(8, d.x - tip.offsetWidth / 2)) + 'px';
  tip.style.top =
    (d.y > tip.offsetHeight + 24
      ? d.y - tip.offsetHeight - 14
      : Math.min(plot.clientHeight - tip.offsetHeight - 5, d.y + 15)) + 'px';
}
export function inspect(index) {
  hideTip();
  const p = state.result.points[index],
    d = current().details[index];
  selected = index;
  panel.innerHTML = `<div class="row"><span class="tiny">${p.train ? 'Training' : 'Validation'} · #${p.id}</span><button class="icon-btn" id="hide-point" aria-label="Close message">${icon('x')}</button></div>
    <p>${esc(p.text)}</p>
    <div class="row">Expected ${tag(p.label)}</div>
    <div class="row" style="margin-top:6px">${names[state.layer]} ${tag(d.predicted)}</div>
    ${!p.train && state.result.maps.frozen && state.result.maps.tuned ? `<p class="tiny">Frozen → tuned · ${esc(labels[state.result.maps.frozen.details[index].predicted])} → ${esc(labels[state.result.maps.tuned.details[index].predicted])}</p>` : ''}
    ${d.review ? '<p class="review">Below the review threshold</p>' : ''}
    <div class="segmented"><button data-detail="scores">Class scores</button><button data-detail="near">Neighbors</button></div>
    <div id="scores-view">
    ${d.scores.map((v, i) => `<div class="score-line"><span>${esc(labels[i])}</span><div class="track"><span style="width:${v * 100}%;background:${colors[i]}"></span></div><span>${percent(v)}</span></div>`).join('')}
    </div><div id="near-view"><p class="tiny">Nearest training messages by cosine similarity in ${current().dimensions} dimensions</p>
    ${d.nearest.map((n) => `<button class="neighbor" data-near="${n.index}">${esc(state.result.points[n.index].text)}<span>${n.similarity.toFixed(2)}</span></button>`).join('')}`;
  function details(tab) {
    detailTab = tab;
    panel.querySelectorAll('[data-detail]').forEach((btn) => {
      const active = btn.dataset.detail === tab;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active);
      $(btn.dataset.detail + '-view').hidden = !active;
    });
  }
  panel
    .querySelectorAll('[data-detail]')
    .forEach((btn) => (btn.onclick = () => details(btn.dataset.detail)));
  details(detailTab);
  panel.hidden = false;
  panel.scrollTop = 0;
  panel.style.left = plotted[index]?.x > plot.clientWidth / 2 ? '12px' : 'auto';
  panel.style.right = plotted[index]?.x > plot.clientWidth / 2 ? 'auto' : '12px';
  $('hide-point').onclick = () => {
    hideDetail();
    draw();
  };
  panel.querySelectorAll('[data-near]').forEach(
    (b) =>
      (b.onclick = () => {
        resetMap();
        inspect(+b.dataset.near);
      }),
  );
  draw();
}
export function expandMap() {
  const expanded = $('map-card').classList.toggle('expanded');
  $('expand').innerHTML = icon(expanded ? 'minimize-2' : 'maximize-2');
  $('expand').ariaLabel = $('expand').title = expanded ? 'Close expanded map' : 'Expand map';
  hideDetail();
  zoom = 1;
  panX = panY = 0;
  draw();
}
function zoomTo(value) {
  const z = Math.min(5, Math.max(1, value));
  panX *= z / zoom;
  panY *= z / zoom;
  zoom = z;
  if (z === 1) panX = panY = 0;
  svg.style.touchAction = z > 1 ? 'none' : 'pan-y';
  draw();
}
$('zoom-in').onclick = () => zoomTo(zoom * 1.35);
$('zoom-out').onclick = () => zoomTo(zoom / 1.35);
$('fit').onclick = () => {
  hideDetail();
  zoomTo(1);
};
$('expand').onclick = expandMap;
$('errors').onchange = () => {
  hideDetail();
  draw();
};
$('legend').onclick = (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  const k = +b.dataset.filter;
  if (hiddenLabels.has(k)) hiddenLabels.delete(k);
  else hiddenLabels.add(k);
  b.setAttribute('aria-pressed', !hiddenLabels.has(k));
  hideDetail();
  draw();
};
svg.addEventListener('pointerover', (e) => {
  if (!drag && e.target.matches('.dot') && e.pointerType !== 'touch') showTip(e.target);
});
svg.addEventListener('pointerout', hideTip);
svg.addEventListener('focusin', (e) => {
  if (e.target.matches('.dot')) showTip(e.target);
});
svg.addEventListener('focusout', hideTip);
svg.addEventListener('keydown', (e) => {
  if (!e.target.matches('.dot')) return;
  if (['Enter', ' '].includes(e.key)) {
    e.preventDefault();
    inspect(+e.target.dataset.index);
    $('hide-point').focus();
  }
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
    e.preventDefault();
    const dots = Array.from(svg.querySelectorAll('.dot'));
    const move = ['ArrowLeft', 'ArrowUp'].includes(e.key) ? -1 : 1;
    const next = dots[(dots.indexOf(e.target) + move + dots.length) % dots.length];
    e.target.tabIndex = -1;
    next.tabIndex = 0;
    next.focus();
  }
});
svg.onpointerdown = (e) => {
  if (!state.result) return;
  drag = {
    x: e.clientX,
    y: e.clientY,
    px: panX,
    py: panY,
    index: e.target.dataset.index,
    moved: false,
  };
  svg.setPointerCapture(e.pointerId);
  hideTip();
};
svg.onpointermove = (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x,
    dy = e.clientY - drag.y;
  if (Math.hypot(dx, dy) > 4) drag.moved = true;
  if (!drag.moved) return;
  svg.classList.add('dragging');
  const clamp = (v, max) => Math.max(-max, Math.min(v, max));
  panX = clamp(drag.px + dx, plot.clientWidth * zoom * 0.42);
  panY = clamp(drag.py + dy, plot.clientHeight * zoom * 0.42);
  draw();
};
svg.onpointerup = () => {
  if (drag && !drag.moved) {
    if (drag.index != null) inspect(+drag.index);
    else {
      hideDetail();
      draw();
    }
  }
  drag = null;
  svg.classList.remove('dragging');
};
svg.onpointercancel = () => {
  drag = null;
  svg.classList.remove('dragging');
};
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape' || $('dialog').open) return;
  if (!panel.hidden) {
    hideDetail();
    draw();
  } else if ($('map-card').classList.contains('expanded')) expandMap();
});
new ResizeObserver(() => {
  hideTip();
  draw();
}).observe(plot);
