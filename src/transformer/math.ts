/** Small dense-math helpers. Matrices are row-major `number[][]` (rows = tokens). */
export type Matrix = number[][];

/** mulberry32: tiny deterministic PRNG returning floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard-normal sampler (Box–Muller) on top of a uniform PRNG. */
export function gaussian(rand: () => number): () => number {
  return () => {
    const u = 1 - rand();
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

export function randomMatrix(rows: number, cols: number, std: number, randn: () => number): Matrix {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => randn() * std));
}

export function zeros(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => new Array<number>(cols).fill(0));
}

export function matmul(a: Matrix, b: Matrix): Matrix {
  const n = a.length;
  const k = b.length;
  const m = b[0].length;
  const out = zeros(n, m);
  for (let i = 0; i < n; i++) {
    for (let p = 0; p < k; p++) {
      const aip = a[i][p];
      const bp = b[p];
      const oi = out[i];
      for (let j = 0; j < m; j++) oi[j] += aip * bp[j];
    }
  }
  return out;
}

export function transpose(a: Matrix): Matrix {
  return a[0].map((_, j) => a.map((row) => row[j]));
}

export function add(a: Matrix, b: Matrix): Matrix {
  return a.map((row, i) => row.map((v, j) => v + b[i][j]));
}

export function addBias(a: Matrix, bias: number[]): Matrix {
  return a.map((row) => row.map((v, j) => v + bias[j]));
}

/** Numerically stable softmax. `-Infinity` entries get probability exactly 0. */
export function softmax(xs: number[]): number[] {
  const max = Math.max(...xs);
  const exps = xs.map((x) => (x === -Infinity ? 0 : Math.exp(x - max)));
  const sum = exps.reduce((s, e) => s + e, 0);
  return exps.map((e) => e / sum);
}

/** GELU, tanh approximation (as used by GPT-2). */
export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

/** Layer norm over the last axis of each row. */
export function layerNorm(x: Matrix, gain: number[], bias: number[], eps = 1e-5): Matrix {
  return x.map((row) => {
    const mean = row.reduce((s, v) => s + v, 0) / row.length;
    const variance = row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length;
    const inv = 1 / Math.sqrt(variance + eps);
    return row.map((v, j) => (v - mean) * inv * gain[j] + bias[j]);
  });
}

/** Sinusoidal positional encoding (Vaswani et al., 2017). Shape [positions, dModel]. */
export function sinusoidalPositions(positions: number, dModel: number): Matrix {
  return Array.from({ length: positions }, (_, pos) =>
    Array.from({ length: dModel }, (_, i) => {
      const freq = Math.pow(10000, -(2 * Math.floor(i / 2)) / dModel);
      return i % 2 === 0 ? Math.sin(pos * freq) : Math.cos(pos * freq);
    }),
  );
}
