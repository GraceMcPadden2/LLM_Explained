import { describe, expect, it } from 'vitest';
import { createModel, forward, causalMask, nextTokenDistribution, softmax, getDefaultTokenizer, DEFAULT_CONFIG, sinusoidalPositions } from './index';

const TEXT = 'the cat sat on the mat';
const model = createModel();
const trace = forward(model, TEXT);
const T = trace.tokens.length;
const { dModel, nHeads, nLayers, dFF } = DEFAULT_CONFIG;
const V = model.tokenizer.vocab.length;
const shape = (m: number[][]) => [m.length, m[0].length];
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

describe('tokenizer', () => {
  const tok = getDefaultTokenizer();
  it('round-trips text', () => {
    expect(tok.decode(tok.encode('the cat sat on the mat .'))).toBe('the cat sat on the mat .');
  });
  it('uses merged pieces for common words and falls back to characters', () => {
    expect(tok.tokenize('the')).toEqual(['▁the']);
    expect(tok.tokenize('zzq').length).toBeGreaterThan(1);
  });
  it('is deterministic', () => {
    expect(getDefaultTokenizer().vocab).toEqual(tok.vocab);
  });
});

describe('shapes', () => {
  it('embeddings', () => {
    expect(shape(trace.tokenEmbeddings)).toEqual([T, dModel]);
    expect(shape(trace.positionalEncodings)).toEqual([T, dModel]);
    expect(shape(trace.embeddings)).toEqual([T, dModel]);
  });
  it('per-layer tensors', () => {
    expect(trace.layers).toHaveLength(nLayers);
    for (const l of trace.layers) {
      expect(l.q).toHaveLength(nHeads);
      for (let h = 0; h < nHeads; h++) {
        expect(shape(l.q[h])).toEqual([T, dModel / nHeads]);
        expect(shape(l.k[h])).toEqual([T, dModel / nHeads]);
        expect(shape(l.v[h])).toEqual([T, dModel / nHeads]);
        expect(shape(l.attentionWeights[h])).toEqual([T, T]);
        expect(shape(l.headOutputs[h])).toEqual([T, dModel / nHeads]);
      }
      expect(shape(l.concat)).toEqual([T, dModel]);
      expect(shape(l.mlpActivation)).toEqual([T, dFF]);
      expect(shape(l.output)).toEqual([T, dModel]);
    }
  });
  it('logits and top-k', () => {
    expect(shape(trace.logits)).toEqual([T, V]);
    expect(trace.nextTokenProbabilities).toHaveLength(V);
    expect(trace.topK).toHaveLength(10);
  });
});

describe('softmax', () => {
  it('attention rows and output distribution sum to 1', () => {
    for (const l of trace.layers) for (const head of l.attentionWeights) for (const row of head) expect(sum(row)).toBeCloseTo(1, 10);
    expect(sum(trace.nextTokenProbabilities)).toBeCloseTo(1, 10);
  });
  it('is stable for large inputs', () => {
    expect(sum(softmax([1000, 1001, 999]))).toBeCloseTo(1, 10);
  });
});

describe('causal mask', () => {
  it('mask matrix is lower-triangular', () => {
    expect(causalMask(3)).toEqual([[true, false, false], [true, true, false], [true, true, true]]);
  });
  it('future positions get exactly zero weight', () => {
    for (const l of trace.layers) for (const head of l.attentionWeights) for (let i = 0; i < T; i++) for (let j = i + 1; j < T; j++) expect(head[i][j]).toBe(0);
  });
  it('earlier outputs do not change when later tokens are appended', () => {
    const short = forward(model, 'the cat sat');
    const long = forward(model, 'the cat sat on the mat');
    const n = short.tokens.length;
    for (let i = 0; i < n; i++) {
      short.logits[i].forEach((v, j) => expect(long.logits[i][j]).toBeCloseTo(v, 9));
    }
  });
});

describe('determinism', () => {
  it('same seed gives identical output', () => {
    const again = forward(createModel(), TEXT);
    expect(again.logits).toEqual(trace.logits);
    expect(again.layers[1].attentionWeights).toEqual(trace.layers[1].attentionWeights);
  });
  it('different seed gives different output', () => {
    expect(forward(createModel({ seed: 7 }), TEXT).logits).not.toEqual(trace.logits);
  });
});

describe('components', () => {
  it('sinusoidal position 0 is [0,1,0,1,...]', () => {
    expect(sinusoidalPositions(1, 4)[0]).toEqual([0, 1, 0, 1]);
  });
  it('residual stream adds branch outputs', () => {
    const l = trace.layers[0];
    expect(l.residualAfterAttention[0][0]).toBeCloseTo(l.input[0][0] + l.attentionOutput[0][0], 12);
    expect(l.output[1][2]).toBeCloseTo(l.residualAfterAttention[1][2] + l.mlpOutput[1][2], 12);
  });
  it('layer norm output has ~zero mean, unit variance', () => {
    const row = trace.layers[0].ln1[T - 1];
    expect(sum(row) / row.length).toBeCloseTo(0, 8);
    expect(sum(row.map((v) => v * v)) / row.length).toBeCloseTo(1, 3);
  });
  it('temperature reshapes the distribution', () => {
    const cold = nextTokenDistribution(trace, model.tokenizer, 0.3);
    const hot = nextTokenDistribution(trace, model.tokenizer, 2);
    expect(cold.topK[0].probability).toBeGreaterThan(hot.topK[0].probability);
    expect(sum(hot.probabilities)).toBeCloseTo(1, 10);
    expect(forward(model, TEXT, { temperature: 0.3 }).topK[0].probability).toBeCloseTo(cold.topK[0].probability, 10);
  });
});

describe('non-degenerate outputs', () => {
  it('attention is neither uniform nor one-hot on average', () => {
    const rows = trace.layers[1].attentionWeights.flatMap((h) => h.slice(2));
    const maxes = rows.map((r) => Math.max(...r));
    const avg = sum(maxes) / maxes.length;
    expect(avg).toBeGreaterThan(1 / T + 0.05);
    expect(avg).toBeLessThan(0.98);
  });
  it('next-token distribution has sensible entropy', () => {
    const p = trace.nextTokenProbabilities;
    const entropy = -sum(p.map((x) => (x > 0 ? x * Math.log(x) : 0)));
    expect(entropy).toBeGreaterThan(0.5);
    expect(entropy).toBeLessThan(Math.log(V) - 0.3);
    expect(trace.topK[0].probability).toBeLessThan(0.9);
  });
  it('all values are finite', () => {
    expect(trace.logits.flat().every(Number.isFinite)).toBe(true);
    expect(trace.layers.every((l) => l.mlpActivation.flat().every(Number.isFinite))).toBe(true);
  });
});
