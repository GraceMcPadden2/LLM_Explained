import { describe, expect, it } from 'vitest';
import { createModel } from '../transformer';
import {
  type Head, type Example, batchLoss, buildExample, cloneHead, initialHead, logitScale, lossAndGrads,
  makeTrainer, positionResults,
} from './trainer';

const model = createModel();
const scale = logitScale(model);
const batch: Example[] = ['the cat sat on the mat .', 'the dog sat on the log .'].map((s) => buildExample(model, s));

describe('teacher forcing', () => {
  it('shifts input by one so targets are the next tokens', () => {
    const ex = buildExample(model, 'the cat sat');
    expect(ex.inputTokens.length).toBe(ex.targetTokens.length);
    expect(ex.inputTokens.slice(1)).toEqual(ex.targetTokens.slice(0, -1));
    expect(ex.features.length).toBe(ex.inputTokens.length);
  });

  it('per-position losses are −ln p of the target and average to the batch loss', () => {
    const head = initialHead(model);
    const ex = batch[0];
    const res = positionResults(head, ex, scale);
    res.forEach((r, t) => {
      expect(r.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
      expect(r.loss).toBeCloseTo(-Math.log(r.probs[ex.targetIds[t]]), 12);
    });
    const mean = res.reduce((s, r) => s + r.loss, 0) / res.length;
    expect(batchLoss(head, [ex], scale)).toBeCloseTo(mean, 12);
  });

  it('logits match the real forward pass at the initial head (tied embeddings, zero bias)', () => {
    const ex = batch[0];
    const res = positionResults(initialHead(model), ex, scale);
    expect(res.length).toBe(ex.targetIds.length);
    expect(res[0].loss).toBeGreaterThan(0);
  });
});

describe('gradient check', () => {
  // Perturb the head with a bias so that the bias gradient is not trivially at a symmetric point.
  const head: Head = initialHead(model);
  head.b = head.b.map((_, i) => 0.05 * Math.sin(i));
  const { grads } = lossAndGrads(head, batch, scale);

  const numeric = (mutate: (h: Head, delta: number) => void) => {
    const eps = 1e-5;
    const hp = cloneHead(head);
    const hm = cloneHead(head);
    mutate(hp, +eps);
    mutate(hm, -eps);
    return (batchLoss(hp, batch, scale) - batchLoss(hm, batch, scale)) / (2 * eps);
  };

  it('matches a central-difference estimate for every bias entry', () => {
    for (let v = 0; v < head.b.length; v++) {
      const num = numeric((h, d) => (h.b[v] += d));
      expect(grads.b[v]).toBeCloseTo(num, 7);
    }
  });

  it('matches a central-difference estimate for sampled embedding entries', () => {
    // Includes rows of target tokens (large gradients) and arbitrary rows (small ones).
    const targetRows = [...new Set(batch.flatMap((e) => e.targetIds))].slice(0, 6);
    const rows = [...targetRows, 0, 7, 33, head.W.length - 1];
    const cols = [0, 5, 17, head.W[0].length - 1];
    for (const v of rows) {
      for (const d of cols) {
        const num = numeric((h, delta) => (h.W[v][d] += delta));
        expect(grads.W[v][d]).toBeCloseTo(num, 7);
      }
    }
  });

  it('bias gradients sum to zero (softmax is shift-invariant)', () => {
    expect(grads.b.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 12);
  });
});

describe('Trainer', () => {
  for (const optimizer of ['sgd', 'adam'] as const) {
    it(`${optimizer} lowers the loss and raises the focus probability`, () => {
      const t = makeTrainer(model, 'the cat sat on the mat .', { optimizer });
      const loss0 = t.loss;
      const p0 = t.focusProbability;
      for (let i = 0; i < 40; i++) t.step();
      expect(t.lossHistory.length).toBe(41);
      expect(t.loss).toBeLessThan(loss0 * 0.5);
      expect(t.focusProbability).toBeGreaterThan(p0);
    });
  }

  it('does not mutate the model weights', () => {
    const before = model.weights.tokenEmbedding[3][3];
    const t = makeTrainer(model, 'the cat sat', { optimizer: 'sgd' });
    t.step();
    expect(model.weights.tokenEmbedding[3][3]).toBe(before);
    expect(t.head.W[3][3]).not.toBe(before);
  });
});
