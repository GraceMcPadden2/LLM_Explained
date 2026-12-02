import './attention.css';
import type { SceneDefinition, SceneHost } from '../engine/scene';
import { segment } from '../engine/easing';
import { type Arrow, arrow, el, heatColor, mixColor } from '../engine/svg';
import { HEAD, LAYER, MAX_TOKENS, computeAttention } from './attention-data';
import { type Selection, detailHtml, esc, num } from './attention-detail';

export const DEFAULT_SENTENCE = 'the dog sat on the log';

/** Scene clock (seconds). Each step's first ~1.5 s is the transition, the rest is a hold for exploring. */
export const STEP_TIMES = [0, 6, 12, 17, 23, 29];
export const DURATION = 36;

const STEPS = [
  {
    time: STEP_TIMES[0],
    caption:
      'Projecting to Q, K and V. Every token’s vector is multiplied by three learned matrices, giving a query (what am I looking for?), a key (what do I offer?) and a value (what do I pass along?). Click a token or a cell to see the dot product behind it.',
  },
  {
    time: STEP_TIMES[1],
    caption:
      'Scores. Multiplying Q by Kᵀ takes the dot product of every query with every key. A big number means “this query and that key point the same way”. Row i holds token i’s score for every token.',
  },
  {
    time: STEP_TIMES[2],
    caption:
      'Scaling. Each score is divided by √d_k (here √12 ≈ 3.46). A dot product of d_k numbers has a spread that grows like √d_k, so without this the scores get large, softmax saturates to one hard 1, and learning stalls. Dividing keeps the spread near 1.',
  },
  {
    time: STEP_TIMES[3],
    caption:
      'The causal mask. A language model predicts the next word, so a token may only look at itself and earlier tokens. Every score above the diagonal (a later token) is set to −∞, which makes its weight exactly 0 after softmax. Nothing can peek at the future.',
  },
  {
    time: STEP_TIMES[4],
    caption:
      'Softmax. Each row is turned into positive weights that sum to 1 (e^score ÷ the row’s total). These are the attention weights: the arcs above the sentence show how much the selected token attends to each earlier token.',
  },
  {
    time: STEP_TIMES[5],
    caption:
      'Weighted sum of V. The output for a token is its attention weights times the value vectors: it blends in more of the tokens it attends to most. This is one head (layer 1, head 1); the model runs several in parallel.',
  },
];

// ---- geometry (viewBox 800 × 480) ----
const W = 800;
const H = 490;
const CELL = 44;
const X0 = 150; // matrix left
const Y0 = 110; // matrix top
const BLOCK_X = [150, 360, 570]; // Q, K, V
const DIM_W = 14;
const Z_X = 580;
const STRIP_Y = 54;
const STRIP_H = 26;
const ARC_Y = 34;

const BASE = '#151922';
const MASKED = '#2a1518';
const LABELS = ['Q · K · V', 'S = Q·Kᵀ', 'S ÷ √d_k', 'causal mask', 'softmax(S)', 'Z = A·V'];

export function divColor(v: number, maxAbs: number): string {
  const t = maxAbs === 0 ? 0 : Math.max(-1, Math.min(1, v / maxAbs));
  return t >= 0 ? mixColor(BASE, '#58c4dd', t) : mixColor(BASE, '#fc6255', -t);
}

function textOn(fill: string): string {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(fill.slice(i, i + 2), 16));
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? '#0b0d12' : '#e8ebf2';
}

const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const maxAbs = (...ms: number[][][]) => Math.max(1e-9, ...ms.flatMap((m) => m.flat().filter(Number.isFinite).map(Math.abs)));

export function stepAt(t: number): number {
  let idx = 0;
  STEP_TIMES.forEach((s, i) => {
    if (t >= s - 1e-9) idx = i;
  });
  return idx;
}

interface Stage {
  start: number;
  dur: number;
  fill: (i: number, j: number) => string;
  text: (i: number, j: number) => string;
}

/** What one score-matrix cell shows at time t: a blend of the stage fills, with text switching at each midpoint. */
export function cellLook(stages: Stage[], t: number, i: number, j: number): { fill: string; text: string } {
  let from = BASE;
  let fill = BASE;
  let text = '';
  for (const s of stages) {
    const to = s.fill(i, j);
    if (t >= s.start) fill = mixColor(from, to, segment(t, s.start, s.dur));
    if (t >= s.start + s.dur / 2) text = s.text(i, j);
    from = to;
  }
  return { fill, text };
}

export function attentionScene(initial = DEFAULT_SENTENCE): SceneDefinition {
  return {
    title: 'Self-attention',
    duration: DURATION,
    steps: STEPS,
    width: W,
    height: H,
    build: (svg, host) => buildAttention(svg, host, initial),
  };
}

function buildAttention(svg: SVGSVGElement, host: SceneHost, initial: string): (t: number) => void {
  let data = computeAttention(initial);
  let sel: Selection = { row: Math.min(1, data.n - 1), col: Math.min(1, data.n - 1), dim: 0, block: 'q' };
  let paint: (t: number) => void = () => {};

  // ---- DOM outside the SVG: sentence input + detail panel ----
  host.extra.innerHTML = `
    <form class="attn-form">
      <label for="attn-input">Your sentence</label>
      <input id="attn-input" type="text" maxlength="60" autocomplete="off" spellcheck="false" value="${esc(initial)}" />
      <button type="submit">Run attention</button>
    </form>
    <p class="attn-status" role="status"></p>
    <section class="attn-detail" aria-label="Matrix math for the selection">
      <div class="attn-pick">
        <label>Key token <select class="attn-key"></select></label>
        <span class="muted">Click a token or a cell in the picture to choose the query.</span>
      </div>
      <div class="attn-math"></div>
    </section>`;
  const form = host.extra.querySelector<HTMLFormElement>('.attn-form')!;
  const input = host.extra.querySelector<HTMLInputElement>('#attn-input')!;
  const status = host.extra.querySelector<HTMLElement>('.attn-status')!;
  const keySelect = host.extra.querySelector<HTMLSelectElement>('.attn-key')!;
  const math = host.extra.querySelector<HTMLElement>('.attn-math')!;

  const setStatus = (msg = '') => {
    status.textContent =
      msg || `Layer ${LAYER + 1}, head ${HEAD + 1} · d_k = ${data.dK} · showing ${data.n} token${data.n === 1 ? '' : 's'} (max ${MAX_TOKENS}).`;
  };

  function select(row: number, patch: Partial<Selection> = {}): void {
    sel = { ...sel, row, col: row, ...patch };
    host.rerender();
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = input.value.trim();
    try {
      data = computeAttention(text);
    } catch {
      setStatus('Type at least one word to run attention on.');
      return;
    }
    sel = { row: data.n - 1, col: data.n - 1, dim: 0, block: 'q' };
    draw();
    setStatus();
    host.rerender();
  });
  keySelect.addEventListener('change', () => {
    sel = { ...sel, col: Number(keySelect.value) };
    host.rerender();
  });

  // ---- SVG drawing ----
  function draw(): void {
    svg.replaceChildren();
    const { n, dK } = data;
    const colX = (j: number) => X0 + j * CELL + CELL / 2;
    const rowY = (i: number) => Y0 + i * CELL;
    const qkvMax = maxAbs(data.q, data.k, data.v);
    const rawMax = maxAbs(data.raw);
    const zMax = maxAbs(data.output);
    const sqrt = Math.sqrt(dK);

    keySelect.innerHTML = data.tokens.map((t, j) => `<option value="${j}">${j + 1}: ${esc(t)}</option>`).join('');

    // Layers back to front.
    const gArcs = el('g', {}, svg);
    const gStrip = el('g', {}, svg);
    const gLabels = el('g', {}, svg);
    const gBlocks = el('g', {}, svg);
    const gMatrix = el('g', {}, svg);
    const gZ = el('g', {}, svg);
    const gHi = el('g', { 'pointer-events': 'none' }, svg);

    const text = (parent: Element, x: number, y: number, s: string, attrs: Record<string, string | number> = {}) => {
      const t = el('text', { x, y, fill: '#e8ebf2', 'font-size': 13, 'font-family': 'ui-monospace, Menlo, monospace', ...attrs }, parent);
      t.textContent = s;
      return t;
    };

    // Token pills (strip across the top + row labels on the left). Both pick the query.
    function pill(parent: Element, x: number, y: number, w: number, h: number, i: number, label: string, fs: number) {
      const g = el('g', { class: 'attn-click', tabindex: 0, role: 'button', 'aria-label': `Select “${data.tokens[i]}” as the query token` }, parent);
      const rect = el('rect', { x, y, width: w, height: h, rx: 6, fill: BASE, stroke: '#58c4dd', 'stroke-width': 2 }, g);
      text(g, x + w / 2, y + h / 2, label, { 'text-anchor': 'middle', 'dominant-baseline': 'central', 'font-size': fs });
      g.addEventListener('click', () => select(i));
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          e.stopPropagation();
          select(i);
        }
      });
      return { g, rect };
    }
    const strip = data.tokens.map((tk, i) => pill(gStrip, colX(i) - (CELL - 4) / 2, STRIP_Y, CELL - 4, STRIP_H, i, clip(tk, 5), 11));
    const rows = data.tokens.map((tk, i) => pill(gLabels, 20, rowY(i) + (CELL - 30) / 2, 112, 30, i, clip(tk, 10), 13));

    // Arcs and weight labels above the sentence.
    const arcs = data.tokens.map(() => el('path', { fill: 'none', stroke: '#ffd34d', 'stroke-linecap': 'round' }, gArcs));
    const wLabels = data.tokens.map((_, j) => text(gArcs, colX(j), STRIP_Y - 7, '', { 'text-anchor': 'middle', 'font-size': 10, fill: '#ffd34d' }));

    // Phase label (left).
    const phase = text(gLabels, 20, 40, '', { fill: '#ffd34d', 'font-size': 14 });
    const phaseSub = text(gLabels, 20, 60, '', { fill: '#9aa3b8', 'font-size': 11 });
    const phaseSub2 = text(gLabels, 20, 76, '', { fill: '#9aa3b8', 'font-size': 11 });

    // Q / K / V blocks.
    const blocks = (['q', 'k', 'v'] as const).map((name, b) => {
      const g = el('g', {}, gBlocks);
      text(g, BLOCK_X[b], Y0 - 10, `${name.toUpperCase()} = X·W_${name.toUpperCase()}`, { fill: '#9aa3b8', 'font-size': 12 });
      const m = data[name];
      m.forEach((row, i) =>
        row.forEach((v, d) => {
          const r = el('rect', {
            class: 'attn-click', x: BLOCK_X[b] + d * DIM_W, y: rowY(i) + (CELL - 26) / 2, width: DIM_W - 1, height: 26, rx: 2,
            fill: divColor(v, qkvMax),
          }, g);
          r.addEventListener('click', () => select(i, { block: name, dim: d }));
        }),
      );
      const hi = el('rect', { x: BLOCK_X[b] - 3, width: dK * DIM_W + 5, height: CELL - 6, rx: 4, fill: 'none', stroke: '#ffd34d', 'stroke-width': 2 }, gHi);
      return { g, hi };
    });

    // Score matrix.
    const stages: Stage[] = [
      { start: 7, dur: 2, fill: (i, j) => divColor(data.raw[i][j], rawMax), text: (i, j) => num(data.raw[i][j]) },
      { start: 12.5, dur: 1.5, fill: (i, j) => divColor(data.scaled[i][j], rawMax), text: (i, j) => num(data.scaled[i][j]) },
      {
        start: 18, dur: 1.5,
        fill: (i, j) => (data.allowed[i][j] ? divColor(data.scaled[i][j], rawMax) : MASKED),
        text: (i, j) => (data.allowed[i][j] ? num(data.scaled[i][j]) : '−∞'),
      },
      // sqrt lifts small weights so the heat map stays readable.
      { start: 23.5, dur: 2, fill: (i, j) => heatColor(Math.sqrt(data.weights[i][j])), text: (i, j) => num(data.weights[i][j]) },
    ];
    const gM = el('g', {}, gMatrix);
    const cells = data.weights.map((row, i) =>
      row.map((_, j) => {
        const r = el('rect', { class: 'attn-click', x: X0 + j * CELL + 1, y: rowY(i) + 1, width: CELL - 3, height: CELL - 3, rx: 4, fill: BASE }, gM);
        const tx = text(gM, X0 + j * CELL + CELL / 2, rowY(i) + CELL / 2, '', { 'text-anchor': 'middle', 'dominant-baseline': 'central', 'font-size': 11, 'pointer-events': 'none' });
        r.addEventListener('click', () => select(i, { col: j }));
        return { r, tx };
      }),
    );
    const sums = data.weights.map((row, i) => text(gM, X0 + n * CELL + 8, rowY(i) + CELL / 2, `Σ=${num(row.reduce((a, b) => a + b, 0))}`, { 'dominant-baseline': 'central', 'font-size': 11, fill: '#83c167' }));
    const rowHi = el('rect', { x: X0 - 3, width: n * CELL + 5, height: CELL, rx: 5, fill: 'none', stroke: '#ffd34d', 'stroke-width': 2 }, gHi);
    const cellHi = el('rect', { width: CELL - 1, height: CELL - 1, rx: 5, fill: 'none', stroke: '#fff', 'stroke-width': 2.5 }, gHi);

    // Output Z block + arrows from the matrix row.
    const gz = el('g', {}, gZ);
    text(gz, Z_X, Y0 - 10, `Z = A·V   (${n}×${dK})`, { fill: '#9aa3b8', 'font-size': 12 });
    const zRects = data.output.map((row, i) =>
      row.map((v, d) => {
        const r = el('rect', { class: 'attn-click', x: Z_X + d * DIM_W, y: rowY(i) + (CELL - 26) / 2, width: DIM_W - 1, height: 26, rx: 2, fill: divColor(v, zMax) }, gz);
        r.addEventListener('click', () => select(i, { block: 'v', dim: d }));
        return r;
      }),
    );
    const zArrows: Arrow[] = data.tokens.map((_, i) => arrow(gz, { from: [X0 + n * CELL + 6, rowY(i) + CELL / 2], to: [Z_X - 8, rowY(i) + CELL / 2], width: 2 }));
    const zHi = el('rect', { x: Z_X - 3, width: dK * DIM_W + 5, height: CELL - 6, rx: 4, fill: 'none', stroke: '#ffd34d', 'stroke-width': 2 }, gHi);

    // ---- the frame function: a pure function of (t, sel, data) ----
    paint = (t: number) => {
      const step = stepAt(t);
      const { row: i, col: j } = sel;
      const qkvOut = 1 - segment(t, 6, 1);
      const qkvIn = [segment(t, 0.3, 0.8), segment(t, 1.4, 0.8), segment(t, 2.5, 0.8)];
      const matrixOp = segment(t, 6.3, 1);
      const arcOp = segment(t, 24, 1.5);
      const zOp = segment(t, 29, 0.6);
      const sumOp = segment(t, 25.3, 0.8) * (1 - segment(t, 29, 0.5));

      phase.textContent = LABELS[step];
      phaseSub.textContent = step === 2 ? `÷ √${dK} = ÷ ${num(sqrt)}` : step === 3 ? 'only j ≤ i is kept' : step === 4 ? 'each row sums to 1' : '';
      phaseSub2.textContent = step === 0 ? `d_k = ${dK}` : '';
      phaseSub.setAttribute('opacity', String(step === 0 ? 0 : 1));

      strip.forEach((p, k) => {
        p.rect.setAttribute('stroke', k === i ? '#ffd34d' : step >= 1 && step <= 4 && k === j ? '#ffffff' : '#58c4dd');
        p.g.setAttribute('aria-pressed', String(k === i));
      });
      rows.forEach((p, k) => {
        p.rect.setAttribute('stroke', k === i ? '#ffd34d' : '#58c4dd');
        p.g.setAttribute('aria-pressed', String(k === i));
      });

      blocks.forEach((b, k) => {
        const op = qkvIn[k] * qkvOut;
        b.g.setAttribute('opacity', String(op));
        b.g.setAttribute('pointer-events', op > 0.5 ? 'auto' : 'none');
        b.hi.setAttribute('y', String(rowY(i) + 3));
        b.hi.setAttribute('opacity', String(op));
      });

      gM.setAttribute('opacity', String(matrixOp));
      gM.setAttribute('pointer-events', matrixOp > 0.5 ? 'auto' : 'none');
      cells.forEach((row, a) =>
        row.forEach((c, b) => {
          const look = cellLook(stages, t, a, b);
          c.r.setAttribute('fill', look.fill);
          c.tx.textContent = look.text;
          c.tx.setAttribute('fill', textOn(look.fill));
        }),
      );
      sums.forEach((s) => s.setAttribute('opacity', String(sumOp)));
      rowHi.setAttribute('y', String(rowY(i)));
      rowHi.setAttribute('opacity', String(matrixOp));
      cellHi.setAttribute('x', String(X0 + j * CELL));
      cellHi.setAttribute('y', String(rowY(i)));
      cellHi.setAttribute('opacity', String(matrixOp * (step >= 1 ? 1 : 0)));

      gz.setAttribute('opacity', String(zOp));
      gz.setAttribute('pointer-events', zOp > 0.5 ? 'auto' : 'none');
      zRects.forEach((row, a) => row.forEach((r) => r.setAttribute('opacity', String(segment(t, 29.8 + 0.15 * a, 0.7)))));
      zArrows.forEach((a, k) => a.setProgress(k === i ? segment(t, 31, 1.2) : 0));
      zHi.setAttribute('y', String(rowY(i) + 3));
      zHi.setAttribute('opacity', String(zOp));

      // Live attention arcs for the selected query, from the real softmax weights.
      const xi = colX(i);
      arcs.forEach((p, k) => {
        const w = data.weights[i][k];
        const show = k !== i && w > 0.001;
        if (show) {
          const xk = colX(k);
          const lift = Math.min(26, 10 + Math.abs(xk - xi) * 0.1);
          p.setAttribute('d', `M ${xi} ${ARC_Y} Q ${(xi + xk) / 2} ${ARC_Y - 2 * lift} ${xk} ${ARC_Y}`);
          p.setAttribute('stroke-width', String(1 + w * 8));
          p.setAttribute('opacity', String(arcOp * (0.35 + 0.65 * Math.min(1, w * 1.5))));
        } else {
          p.setAttribute('opacity', '0');
        }
        const label = wLabels[k];
        label.textContent = data.allowed[i][k] ? num(w) : '';
        label.setAttribute('opacity', String(arcOp));
      });

      // Detail panel.
      keySelect.value = String(j);
      keySelect.disabled = step === 0 || step === 5;
      math.innerHTML = detailHtml(data, sel, step);
    };
  }

  draw();
  setStatus();
  return (t) => paint(t);
}
