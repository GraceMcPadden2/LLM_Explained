import { type Matrix, WORD_MARK, causalMask, createModel, forward, matmul, transpose, type Model } from '../transformer';

/** Most tokens drawn at once; the causal structure means a prefix is exact, so we slice. */
export const MAX_TOKENS = 8;
export const LAYER = 0;
export const HEAD = 0;

export interface AttentionData {
  /** Display labels (word-boundary marker removed). */
  tokens: string[];
  n: number;
  dModel: number;
  dK: number;
  /** Layer-normed inputs X [n, dModel]. */
  x: Matrix;
  /** Head projection weights [dModel, dK]. */
  wq: Matrix;
  wk: Matrix;
  wv: Matrix;
  q: Matrix;
  k: Matrix;
  v: Matrix;
  /** Q·Kᵀ before scaling [n, n]. */
  raw: Matrix;
  /** raw / √dK. */
  scaled: Matrix;
  /** Causal mask: allowed[i][j] = j <= i. */
  allowed: boolean[][];
  /** Scaled scores with -Infinity above the diagonal. */
  masked: Matrix;
  /** softmax(masked), straight from the inference library. */
  weights: Matrix;
  /** weights · V from the inference library [n, dK]. */
  output: Matrix;
}

let cached: Model | null = null;
const model = () => (cached ??= createModel());

const head = (m: Matrix, n: number): Matrix => m.slice(0, n).map((r) => r.slice());
const block = (m: Matrix, n: number): Matrix => m.slice(0, n).map((r) => r.slice(0, n));

/** Run the tiny transformer on `text` and extract layer 1, head 1's attention tensors. */
export function computeAttention(text: string, max = MAX_TOKENS): AttentionData {
  const m = model();
  const trace = forward(m, text);
  const layer = trace.layers[LAYER];
  const n = Math.min(trace.tokens.length, max);
  const q = head(layer.q[HEAD], n);
  const k = head(layer.k[HEAD], n);
  const dK = q[0].length;
  const raw = matmul(q, transpose(k));
  const allowed = causalMask(n);
  const scaled = raw.map((row) => row.map((s) => s / Math.sqrt(dK)));
  return {
    tokens: trace.tokens.slice(0, n).map((t) => t.split(WORD_MARK).join('') || t),
    n,
    dModel: m.config.dModel,
    dK,
    x: head(layer.ln1, n),
    wq: m.weights.layers[LAYER].wq[HEAD],
    wk: m.weights.layers[LAYER].wk[HEAD],
    wv: m.weights.layers[LAYER].wv[HEAD],
    q,
    k,
    v: head(layer.v[HEAD], n),
    raw,
    scaled,
    allowed,
    masked: block(layer.scores[HEAD], n),
    weights: block(layer.attentionWeights[HEAD], n),
    output: head(layer.headOutputs[HEAD], n),
  };
}
