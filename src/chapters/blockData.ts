import { WORD_MARK, createModel, forward, type ForwardTrace, type Model } from '../transformer';

/** The sentence every block-level chapter explains, so views stay consistent with each other. */
export const SAMPLE_TEXT = 'the dog sat on the park .';

let cached: { model: Model; trace: ForwardTrace } | null = null;

/** Run the real inference library once; chapters share the resulting intermediate tensors. */
export function blockData(): { model: Model; trace: ForwardTrace } {
  if (!cached) {
    const model = createModel();
    cached = { model, trace: forward(model, SAMPLE_TEXT) };
  }
  return cached;
}

/** Tokens without the BPE word-boundary marker, for on-screen labels. */
export function displayTokens(trace: ForwardTrace): string[] {
  return trace.tokens.map((t) => t.split(WORD_MARK).join('') || t);
}

export function mean(xs: readonly number[]): number {
  return xs.reduce((s, v) => s + v, 0) / xs.length;
}

/** Population variance, matching the layer norm in the inference library. */
export function variance(xs: readonly number[]): number {
  const m = mean(xs);
  return xs.reduce((s, v) => s + (v - m) ** 2, 0) / xs.length;
}

export function maxAbs(...rows: readonly (readonly number[])[]): number {
  let m = 0;
  for (const r of rows) for (const v of r) m = Math.max(m, Math.abs(v));
  return m;
}

/** Count `values` into `bins` equal-width bins over [-range, range]. */
export function histogram(values: readonly number[], bins: number, range: number): number[] {
  const counts = new Array<number>(bins).fill(0);
  for (const v of values) {
    const i = Math.floor(((v + range) / (2 * range)) * bins);
    counts[Math.min(bins - 1, Math.max(0, i))]++;
  }
  return counts;
}

/** Layer norm of one row with unit gain and zero bias (the library's initial parameters). */
export function normalize(row: readonly number[], eps = 1e-5): number[] {
  const m = mean(row);
  const inv = 1 / Math.sqrt(variance(row) + eps);
  return row.map((v) => (v - m) * inv);
}
