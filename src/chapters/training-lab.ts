import './training.css';
import { createModel, type Model } from '../transformer';
import { DEFAULT_LR, makeTrainer, type OptimizerKind, type Trainer } from '../training/trainer';
import { el } from '../engine/svg';

const DEFAULT_SENTENCE = 'the cat sat on the mat .';

let labSeq = 0;
let sharedModel: Model | undefined;

/** Pure: SVG polyline `points` for a series scaled into a w×h box. Exported for tests. */
export function seriesPoints(values: number[], w: number, h: number, min: number, max: number, pad = 6): string {
  const span = max - min || 1;
  return values
    .map((v, i) => {
      const x = pad + (values.length === 1 ? 0 : (i / (values.length - 1)) * (w - 2 * pad));
      const y = h - pad - ((v - min) / span) * (h - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

function chart(title: string, color: string, id: string) {
  const w = 360;
  const h = 150;
  const wrap = document.createElement('figure');
  wrap.className = 'lab-chart';
  const cap = document.createElement('figcaption');
  cap.id = id;
  cap.textContent = title;
  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-labelledby': id });
  el('rect', { width: w, height: h, rx: 6, fill: '#000', stroke: '#2a3142' }, svg);
  const line = el('polyline', { fill: 'none', stroke: color, 'stroke-width': 2.5, 'stroke-linejoin': 'round' }, svg);
  const dot = el('circle', { r: 4, fill: color }, svg);
  const label = el('text', { x: 10, y: 18, fill: '#9aa3b8', 'font-size': 12, 'font-family': 'ui-monospace, Menlo, monospace' }, svg);
  wrap.append(cap, svg);
  return {
    wrap,
    update(values: number[], min: number, max: number, fmt: (v: number) => string) {
      const pts = seriesPoints(values, w, h, min, max);
      line.setAttribute('points', pts);
      const last = pts.split(' ').at(-1)!.split(',');
      dot.setAttribute('cx', last[0]);
      dot.setAttribute('cy', last[1]);
      label.textContent = fmt(values[values.length - 1]);
    },
  };
}

/** Interactive mini training loop on the output layer (embedding matrix + bias). */
export function mountTrainingLab(): HTMLElement {
  const id = `lab-${labSeq++}`;
  const root = document.createElement('div');
  root.className = 'lab';
  root.innerHTML = `
    <h3 class="lab-title">Try it: train the output layer yourself</h3>
    <p class="lab-intro">Type a sentence. The model will learn to predict each next token of it (plus two fixed companion sentences, forming a batch of three). Each click on <strong>Step</strong> runs one real forward pass, backward pass and optimizer update on the output embedding and bias.</p>
    <form class="lab-form">
      <label for="${id}-s">Your sentence</label>
      <input id="${id}-s" type="text" value="${DEFAULT_SENTENCE}" maxlength="80" autocomplete="off" spellcheck="false" />
      <label for="${id}-o">Optimizer</label>
      <select id="${id}-o"><option value="adam">Adam</option><option value="sgd">SGD</option></select>
      <label for="${id}-lr">Learning rate <output id="${id}-lrv"></output></label>
      <input id="${id}-lr" type="range" min="-3" max="1.5" step="0.05" />
      <div class="lab-buttons">
        <button type="button" data-act="step">Step</button>
        <button type="button" data-act="step10">Step ×10</button>
        <button type="button" data-act="reset">Reset</button>
      </div>
    </form>
    <p class="lab-error" role="alert" hidden></p>
    <p class="lab-status" aria-live="polite"></p>
    <div class="lab-next"></div>
    <div class="lab-charts"></div>`;

  const q = <T extends HTMLElement>(s: string) => root.querySelector<T>(s)!;
  const sentence = q<HTMLInputElement>(`#${id}-s`);
  const optSel = q<HTMLSelectElement>(`#${id}-o`);
  const lrInput = q<HTMLInputElement>(`#${id}-lr`);
  const lrOut = q<HTMLOutputElement>(`#${id}-lrv`);
  const errorEl = q('.lab-error');
  const status = q('.lab-status');
  const nextEl = q('.lab-next');
  const charts = q('.lab-charts');
  const lossChart = chart('Batch loss (lower is better)', '#ffd34d', `${id}-c1`);
  const probChart = chart('Probability of the true next token after your sentence', '#83c167', `${id}-c2`);
  charts.append(lossChart.wrap, probChart.wrap);

  let trainer: Trainer | null = null;
  const lr = () => 10 ** Number(lrInput.value);
  const setLrSlider = (v: number) => {
    lrInput.value = String(Math.log10(v));
    lrOut.textContent = lr().toPrecision(2);
  };
  setLrSlider(DEFAULT_LR.adam);

  const rebuild = () => {
    sharedModel ??= createModel();
    errorEl.hidden = true;
    try {
      trainer = makeTrainer(sharedModel, sentence.value.trim() || DEFAULT_SENTENCE, {
        optimizer: optSel.value as OptimizerKind,
        learningRate: lr(),
      });
    } catch {
      trainer = null;
      errorEl.hidden = false;
      errorEl.textContent = 'Please enter a sentence with at least two tokens (for example, two words).';
    }
    draw();
  };

  const draw = () => {
    const buttons = root.querySelectorAll<HTMLButtonElement>('.lab-buttons button[data-act^=step]');
    buttons.forEach((b) => (b.disabled = trainer === null));
    if (!trainer) return;
    const t = trainer;
    t.learningRate = lr();
    const ex = t.focus;
    const last = t.focusPositions().at(-1)!;
    const target = ex.targetTokens.at(-1)!;
    const ctx = ex.inputTokens.join('');
    status.textContent = `Step ${t.stepCount}: loss ${t.loss.toFixed(3)} · P("${target}" | "${ctx}") = ${(t.focusProbability * 100).toFixed(1)}%`;
    const top = last.probs
      .map((p, i) => ({ p, tok: t.model.tokenizer.vocab[i], isTarget: i === ex.targetIds.at(-1) }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 5);
    if (!top.some((r) => r.isTarget)) {
      const i = ex.targetIds.at(-1)!;
      top.push({ p: last.probs[i], tok: t.model.tokenizer.vocab[i], isTarget: true });
    }
    nextEl.innerHTML = `<p class="lab-next-title">Next-token prediction after “${ctx.replaceAll('▁', ' ').trim()}” (true next token highlighted):</p>`;
    const list = document.createElement('ul');
    list.className = 'lab-bars';
    for (const r of top) {
      const li = document.createElement('li');
      li.className = r.isTarget ? 'is-target' : '';
      li.innerHTML = `<span class="lab-tok"></span><span class="lab-bar"><span></span></span><span class="lab-pct"></span>`;
      li.querySelector('.lab-tok')!.textContent = r.tok;
      (li.querySelector('.lab-bar span') as HTMLElement).style.width = `${Math.max(0.5, r.p * 100)}%`;
      li.querySelector('.lab-pct')!.textContent = `${(r.p * 100).toFixed(1)}%`;
      list.appendChild(li);
    }
    nextEl.appendChild(list);
    const maxLoss = Math.max(...t.lossHistory);
    lossChart.update(t.lossHistory, 0, maxLoss, (v) => `loss ${v.toFixed(2)}`);
    probChart.update(t.focusHistory, 0, 1, (v) => `p ${(v * 100).toFixed(1)}%`);
  };

  const doSteps = (n: number) => {
    if (!trainer) return;
    for (let i = 0; i < n; i++) trainer.step();
    draw();
  };

  q('[data-act=step]').addEventListener('click', () => doSteps(1));
  q('[data-act=step10]').addEventListener('click', () => doSteps(10));
  q('[data-act=reset]').addEventListener('click', rebuild);
  q('.lab-form').addEventListener('submit', (e) => {
    e.preventDefault();
    rebuild();
  });
  sentence.addEventListener('change', rebuild);
  optSel.addEventListener('change', () => {
    setLrSlider(DEFAULT_LR[optSel.value as OptimizerKind]);
    rebuild();
  });
  lrInput.addEventListener('input', () => {
    lrOut.textContent = lr().toPrecision(2);
    if (trainer) trainer.learningRate = lr();
  });

  rebuild();
  return root;
}
