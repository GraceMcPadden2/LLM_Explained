import type { AttentionData } from './attention-data';

export interface Selection {
  /** Query token (row). */
  row: number;
  /** Key token (column) for the selected score cell. */
  col: number;
  /** Feature dimension shown for the projection / weighted-sum math. */
  dim: number;
  /** Which projection block was last clicked. */
  block: 'q' | 'k' | 'v';
}

export const STEP_PROJECT = 0;
export const STEP_SCORES = 1;
export const STEP_SCALE = 2;
export const STEP_MASK = 3;
export const STEP_SOFTMAX = 4;
export const STEP_SUM = 5;

export const esc = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export function num(v: number, digits = 2): string {
  if (v === -Infinity) return '−∞';
  const s = v.toFixed(digits);
  const z = Number(s) === 0 ? s.replace('-', '') : s;
  return z.replace('-', '−');
}

/** "a·b + c·d + … + (n more)" for a dot product of two equal-length sequences. */
export function termsOf(a: number[], b: number[], shown = 3): string {
  const parts = a.slice(0, shown).map((x, i) => `(${num(x)})(${num(b[i])})`);
  const more = a.length - shown;
  return parts.join(' + ') + (more > 0 ? ` + … <span class="muted">(${more} more terms)</span>` : '');
}

const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);

/** The live "matrix math" for the current step and selection, as safe HTML. */
export function detailHtml(d: AttentionData, sel: Selection, step: number): string {
  const { row: i, col: j, dim } = sel;
  const ti = esc(d.tokens[i]);
  const tj = esc(d.tokens[j]);
  const col = (m: number[][], c: number) => m.map((r) => r[c]);
  const sqrt = Math.sqrt(d.dK);

  switch (step) {
    case STEP_PROJECT: {
      const name = sel.block.toUpperCase();
      const w = { q: d.wq, k: d.wk, v: d.wv }[sel.block];
      const out = { q: d.q, k: d.k, v: d.v }[sel.block];
      return `
        <h4>${name} for “${ti}”, feature ${dim + 1}</h4>
        <p class="eq">${sel.block}<sub>${i + 1}</sub>[${dim + 1}] = x<sub>${i + 1}</sub> · W<sub>${name}</sub>[:, ${dim + 1}]</p>
        <p class="eq">= ${termsOf(d.x[i], col(w, dim))}</p>
        <p class="eq result">= ${num(out[i][dim])}</p>
        <p class="muted">x is the ${d.dModel}-number vector for “${ti}”; each of the ${d.dK} features of ${name} is one dot product like this.</p>`;
    }
    case STEP_SCORES: {
      return `
        <h4>Score: “${ti}” (query) → “${tj}” (key)</h4>
        <p class="eq">S[${i + 1},${j + 1}] = q<sub>${i + 1}</sub> · k<sub>${j + 1}</sub></p>
        <p class="eq">= ${termsOf(d.q[i], d.k[j])}</p>
        <p class="eq result">= ${num(d.raw[i][j])}</p>`;
    }
    case STEP_SCALE: {
      return `
        <h4>Scaling the score for “${ti}” → “${tj}”</h4>
        <p class="eq">S′ = S / √d<sub>k</sub> = ${num(d.raw[i][j])} / √${d.dK} = ${num(d.raw[i][j])} / ${num(sqrt)}</p>
        <p class="eq result">= ${num(d.scaled[i][j])}</p>
        <p class="muted">Without this, the dot product of ${d.dK}-number vectors grows with d<sub>k</sub>, which would push softmax toward a single hard 1.</p>`;
    }
    case STEP_MASK: {
      return d.allowed[i][j]
        ? `<h4>Mask for “${ti}” → “${tj}”</h4>
           <p class="eq">${j + 1} ≤ ${i + 1}, so “${tj}” is not in the future.</p>
           <p class="eq result">score stays ${num(d.scaled[i][j])}</p>`
        : `<h4>Mask for “${ti}” → “${tj}”</h4>
           <p class="eq">${j + 1} &gt; ${i + 1}, so “${tj}” comes <em>after</em> “${ti}”.</p>
           <p class="eq result">score ${num(d.scaled[i][j])} → −∞</p>
           <p class="muted">e<sup>−∞</sup> = 0, so this token gets exactly zero attention.</p>`;
    }
    case STEP_SOFTMAX: {
      const allowed = d.masked[i].filter((s) => s !== -Infinity);
      const exps = allowed.map(Math.exp);
      const sum = exps.reduce((a, b) => a + b, 0);
      const target = d.allowed[i][j]
        ? `<p class="eq">weight = e<sup>${num(d.masked[i][j])}</sup> / Σ = ${num(Math.exp(d.masked[i][j]))} / ${num(sum)}</p>
           <p class="eq result">= ${num(d.weights[i][j], 3)}</p>`
        : `<p class="eq">e<sup>−∞</sup> / Σ = 0 / ${num(sum)}</p><p class="eq result">= 0.000</p>`;
      const rowText = d.weights[i].map((w, k) => `${esc(d.tokens[k])} ${num(w)}`).join(' · ');
      return `
        <h4>Softmax across the row for “${ti}”</h4>
        <p class="eq">Σ = ${exps.map((e) => num(e)).join(' + ')} = ${num(sum)}</p>
        ${target}
        <p class="muted">Row ${i + 1}: ${rowText} (sums to ${num(d.weights[i].reduce((a, b) => a + b, 0))})</p>`;
    }
    default: {
      const ws = d.weights[i].slice(0, i + 1);
      const vs = d.v.slice(0, i + 1).map((r) => r[dim]);
      return `
        <h4>Weighted sum for “${ti}”, feature ${dim + 1}</h4>
        <p class="eq">z<sub>${i + 1}</sub>[${dim + 1}] = Σ<sub>j</sub> w<sub>${i + 1}j</sub> · v<sub>j</sub>[${dim + 1}]</p>
        <p class="eq">= ${termsOf(ws, vs)}</p>
        <p class="eq result">= ${num(dot(ws, vs))}</p>
        <p class="muted">Each value vector is blended in proportion to its attention weight. Masked tokens have weight 0 and add nothing.</p>`;
    }
  }
}
