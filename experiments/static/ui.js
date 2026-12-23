export const $ = (id) => document.getElementById(id);
export const esc = (text) =>
  String(text)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
export const icon = (name) =>
  `<svg class="icon" aria-hidden="true"><use href="icons.svg#${name}"/></svg>`;
export const percent = (x) => `${+(100 * x).toFixed(1)}%`;
export const capitalize = (s) => s.charAt(0).toUpperCase() + s.slice(1);
export const names = { tfidf: 'TF-IDF', frozen: 'Frozen', tuned: 'Fine-tuned' };
export let labels = [];
export const colors = ['#fc7955', '#0cb496', '#8460ef', '#418af6'];
export const dark = ['#b44424', '#087763', '#6642ca', '#2464be'];
export function setLabels(result) {
  labels = result.config.dataset_id === 'banking' ? result.labels.map(capitalize) : result.labels;
  for (let i = colors.length; i < labels.length; i++) {
    const hue = Math.round((i * 137.508 + 143) % 360);
    colors.push(`hsl(${hue} 68% 54%)`);
    dark.push(`hsl(${hue} 70% 32%)`);
  }
}
export const tag = (k) =>
  `<span class="tag" style="--tint:color-mix(in srgb, ${colors[k]} 10%, white);--dark:${dark[k]};--color:${colors[k]}"><span class="key"></span>${esc(labels[k])}</span>`;
export const state = { result: null, layer: 'tuned', busy: false, defaults: null };
export async function api(path, body) {
  const res = await fetch(
    '/api/' + path,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        },
  );
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Request failed');
  return data;
}
export function modal(title, html, wide = false) {
  $('modal-title').textContent = title;
  $('modal-body').innerHTML = html;
  $('dialog').classList.toggle('wide', wide);
  $('dialog').showModal();
}
let toastTimer;
export function notify(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($('toast').hidden = true), 4000);
}
export function error(message) {
  $('alert').textContent = message;
  $('alert').hidden = !message;
}
