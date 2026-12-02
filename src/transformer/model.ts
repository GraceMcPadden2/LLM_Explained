import {
  type Matrix,
  add,
  addBias,
  gaussian,
  gelu,
  layerNorm,
  matmul,
  mulberry32,
  randomMatrix,
  sinusoidalPositions,
  softmax,
  transpose,
} from './math';
import { type Tokenizer, getDefaultTokenizer } from './tokenizer';

export interface ModelConfig {
  dModel: number;
  nHeads: number;
  nLayers: number;
  /** Hidden width of the MLP (usually 4 × dModel). */
  dFF: number;
  maxSeqLen: number;
  seed: number;
  /** Multiplier on Q/K weights; larger values give sharper attention. */
  attentionSharpness: number;
  /** Multiplier on final logits. */
  logitScale: number;
}

export const DEFAULT_CONFIG: ModelConfig = {
  dModel: 48,
  nHeads: 4,
  nLayers: 2,
  dFF: 192,
  maxSeqLen: 64,
  seed: 1337,
  attentionSharpness: 2.5,
  logitScale: 2.5,
};

interface LayerWeights {
  ln1: { gain: number[]; bias: number[] };
  /** Per-head projections, each [dModel, dHead]. */
  wq: Matrix[];
  wk: Matrix[];
  wv: Matrix[];
  /** Output projection [dModel, dModel]. */
  wo: Matrix;
  ln2: { gain: number[]; bias: number[] };
  w1: Matrix; // [dModel, dFF]
  b1: number[];
  w2: Matrix; // [dFF, dModel]
  b2: number[];
}

export interface Weights {
  /** Token embedding [vocab, dModel]; reused (tied) as the unembedding. */
  tokenEmbedding: Matrix;
  layers: LayerWeights[];
  lnFinal: { gain: number[]; bias: number[] };
}

export interface Model {
  config: ModelConfig;
  tokenizer: Tokenizer;
  weights: Weights;
}

const ones = (n: number) => new Array<number>(n).fill(1);
const zeroVec = (n: number) => new Array<number>(n).fill(0);

/** Build a model whose weights are fully determined by `config.seed`. */
export function createModel(overrides: Partial<ModelConfig> = {}, tokenizer: Tokenizer = getDefaultTokenizer()): Model {
  const config = { ...DEFAULT_CONFIG, ...overrides };
  const { dModel, nHeads, nLayers, dFF } = config;
  if (dModel % nHeads !== 0) throw new Error('dModel must be divisible by nHeads');
  const dHead = dModel / nHeads;
  const randn = gaussian(mulberry32(config.seed));
  const proj = (rows: number, cols: number, gain = 1) => randomMatrix(rows, cols, gain / Math.sqrt(rows), randn);

  const tokenEmbedding = randomMatrix(tokenizer.vocab.length, dModel, 1, randn);
  const layers: LayerWeights[] = [];
  for (let l = 0; l < nLayers; l++) {
    const heads = (gain: number) => Array.from({ length: nHeads }, () => proj(dModel, dHead, gain));
    layers.push({
      ln1: { gain: ones(dModel), bias: zeroVec(dModel) },
      wq: heads(Math.sqrt(config.attentionSharpness)),
      wk: heads(Math.sqrt(config.attentionSharpness)),
      wv: heads(1),
      // Residual-branch outputs are damped so deeper layers refine rather than overwrite.
      wo: proj(dModel, dModel, 0.6),
      ln2: { gain: ones(dModel), bias: zeroVec(dModel) },
      w1: proj(dModel, dFF, Math.SQRT2),
      b1: zeroVec(dFF),
      w2: proj(dFF, dModel, 0.6),
      b2: zeroVec(dModel),
    });
  }
  return {
    config,
    tokenizer,
    weights: { tokenEmbedding, layers, lnFinal: { gain: ones(dModel), bias: zeroVec(dModel) } },
  };
}

export interface LayerTrace {
  /** Input residual stream to this layer [T, dModel]. */
  input: Matrix;
  ln1: Matrix;
  /** [head][T, dHead] */
  q: Matrix[];
  k: Matrix[];
  v: Matrix[];
  /** Scaled scores QKᵀ/√dHead with the causal mask applied (-Infinity above diagonal). [head][T, T] */
  scores: Matrix[];
  /** softmax(scores); each row sums to 1 and is 0 above the diagonal. [head][T, T] */
  attentionWeights: Matrix[];
  /** weights · V per head. [head][T, dHead] */
  headOutputs: Matrix[];
  /** Concatenated heads [T, dModel]. */
  concat: Matrix;
  /** After output projection Wo. */
  attentionOutput: Matrix;
  /** input + attentionOutput. */
  residualAfterAttention: Matrix;
  ln2: Matrix;
  /** MLP hidden pre-activation [T, dFF]. */
  mlpPreActivation: Matrix;
  /** After GELU [T, dFF]. */
  mlpActivation: Matrix;
  mlpOutput: Matrix;
  /** residualAfterAttention + mlpOutput. */
  output: Matrix;
}

export interface TokenProbability {
  id: number;
  token: string;
  logit: number;
  probability: number;
}

export interface ForwardTrace {
  text: string;
  tokens: string[];
  tokenIds: number[];
  tokenEmbeddings: Matrix;
  positionalEncodings: Matrix;
  /** tokenEmbeddings + positionalEncodings. */
  embeddings: Matrix;
  layers: LayerTrace[];
  finalLayerNorm: Matrix;
  /** [T, vocab] */
  logits: Matrix;
  temperature: number;
  /** softmax(logits[last] / temperature) over the full vocab. */
  nextTokenProbabilities: number[];
  topK: TokenProbability[];
}

/** Causal mask: position i may only attend to positions j <= i. */
export function causalMask(n: number): boolean[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => j <= i));
}

/** Scaled dot-product attention with a causal mask for one head. */
export function scaledDotProductAttention(q: Matrix, k: Matrix, v: Matrix) {
  const dHead = q[0].length;
  const mask = causalMask(q.length);
  const raw = matmul(q, transpose(k));
  const scores = raw.map((row, i) => row.map((s, j) => (mask[i][j] ? s / Math.sqrt(dHead) : -Infinity)));
  const weights = scores.map(softmax);
  return { scores, weights, output: matmul(weights, v) };
}

/** Top-k tokens from a logit vector at a given temperature. */
export function topKFromLogits(logits: number[], tokenizer: Tokenizer, k: number, temperature: number): TokenProbability[] {
  const probs = softmax(logits.map((l) => l / temperature));
  return probs
    .map((probability, id) => ({ id, token: tokenizer.vocab[id], logit: logits[id], probability }))
    .sort((a, b) => b.probability - a.probability || a.id - b.id)
    .slice(0, k);
}

/** Re-derive the next-token distribution from a trace at a new temperature (no recompute of the network). */
export function nextTokenDistribution(trace: ForwardTrace, tokenizer: Tokenizer, temperature: number, k = 10) {
  const last = trace.logits[trace.logits.length - 1];
  return {
    temperature,
    probabilities: softmax(last.map((l) => l / temperature)),
    topK: topKFromLogits(last, tokenizer, k, temperature),
  };
}

export interface ForwardOptions {
  temperature?: number;
  topK?: number;
}

/** Run the model on `text`, returning every intermediate tensor. */
export function forward(model: Model, text: string, options: ForwardOptions = {}): ForwardTrace {
  const { config, tokenizer, weights } = model;
  const temperature = options.temperature ?? 1;
  if (!(temperature > 0)) throw new Error('temperature must be > 0');
  const tokens = tokenizer.tokenize(text).slice(0, config.maxSeqLen);
  if (tokens.length === 0) throw new Error('text produced no tokens');
  const tokenIds = tokens.map((t) => Math.max(0, tokenizer.vocab.indexOf(t)));
  const { dModel, nHeads } = config;

  const tokenEmbeddings = tokenIds.map((id) => weights.tokenEmbedding[id].slice());
  const positionalEncodings = sinusoidalPositions(tokens.length, dModel);
  const embeddings = add(tokenEmbeddings, positionalEncodings);

  let x = embeddings;
  const layers: LayerTrace[] = [];
  for (const w of weights.layers) {
    const input = x;
    const ln1 = layerNorm(input, w.ln1.gain, w.ln1.bias);
    const q: Matrix[] = [];
    const k: Matrix[] = [];
    const v: Matrix[] = [];
    const scores: Matrix[] = [];
    const attentionWeights: Matrix[] = [];
    const headOutputs: Matrix[] = [];
    for (let h = 0; h < nHeads; h++) {
      const qh = matmul(ln1, w.wq[h]);
      const kh = matmul(ln1, w.wk[h]);
      const vh = matmul(ln1, w.wv[h]);
      const att = scaledDotProductAttention(qh, kh, vh);
      q.push(qh);
      k.push(kh);
      v.push(vh);
      scores.push(att.scores);
      attentionWeights.push(att.weights);
      headOutputs.push(att.output);
    }
    const concat = input.map((_, t) => headOutputs.flatMap((ho) => ho[t]));
    const attentionOutput = matmul(concat, w.wo);
    const residualAfterAttention = add(input, attentionOutput);
    const ln2 = layerNorm(residualAfterAttention, w.ln2.gain, w.ln2.bias);
    const mlpPreActivation = addBias(matmul(ln2, w.w1), w.b1);
    const mlpActivation = mlpPreActivation.map((row) => row.map(gelu));
    const mlpOutput = addBias(matmul(mlpActivation, w.w2), w.b2);
    const output = add(residualAfterAttention, mlpOutput);
    layers.push({
      input, ln1, q, k, v, scores, attentionWeights, headOutputs, concat, attentionOutput,
      residualAfterAttention, ln2, mlpPreActivation, mlpActivation, mlpOutput, output,
    });
    x = output;
  }

  const finalLayerNorm = layerNorm(x, weights.lnFinal.gain, weights.lnFinal.bias);
  // Unembedding: project back onto the (tied) token embedding matrix.
  const scale = config.logitScale / Math.sqrt(dModel);
  const logits = matmul(finalLayerNorm, transpose(weights.tokenEmbedding)).map((row) => row.map((l) => l * scale));
  const last = logits[logits.length - 1];
  const topK = topKFromLogits(last, tokenizer, options.topK ?? 10, temperature);

  return {
    text, tokens, tokenIds, tokenEmbeddings, positionalEncodings, embeddings, layers,
    finalLayerNorm, logits, temperature,
    nextTokenProbabilities: softmax(last.map((l) => l / temperature)),
    topK,
  };
}
