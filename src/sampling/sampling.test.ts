import { describe, expect, it } from 'vitest';
import { DEFAULT_SAMPLING, nextDistribution, sampleCandidate, unwritableIds } from './sampling';
import { softmax } from '../transformer';

const vocab = ['<unk>', '▁', 'a', 'b', 'c', 'd'];
const logits = [9, 9, 2, 1, 0, -1];
const banned = unwritableIds(vocab, '<unk>', '▁');

describe('nextDistribution', () => {
  it('bans unwritable tokens and matches a plain softmax over the rest', () => {
    expect(banned).toEqual(new Set([0, 1]));
    const d = nextDistribution(logits, vocab, { ...DEFAULT_SAMPLING, topK: 99 }, banned);
    expect(d.candidates.map((c) => c.token)).toEqual(['a', 'b', 'c', 'd']);
    const ref = softmax([2, 1, 0, -1]);
    d.candidates.forEach((c, i) => expect(c.baseProbability).toBeCloseTo(ref[i], 10));
    expect(d.candidates.reduce((s, c) => s + c.probability, 0)).toBeCloseTo(1, 10);
  });

  it('temperature sharpens and flattens', () => {
    const cold = nextDistribution(logits, vocab, { ...DEFAULT_SAMPLING, temperature: 0.2, topK: 9 }, banned);
    const hot = nextDistribution(logits, vocab, { ...DEFAULT_SAMPLING, temperature: 2.5, topK: 9 }, banned);
    expect(cold.candidates[0].baseProbability).toBeGreaterThan(0.99);
    expect(hot.candidates[0].baseProbability).toBeLessThan(0.5);
    expect(cold.candidates[0].scaled).toBeCloseTo(2 / 0.2);
  });

  it('top-k keeps k tokens and renormalizes', () => {
    const d = nextDistribution(logits, vocab, { temperature: 1, topK: 2, topP: 1 }, banned);
    expect(d.keptCount).toBe(2);
    expect(d.candidates.map((c) => c.cutBy)).toEqual([null, null, 'top-k', 'top-k']);
    expect(d.candidates[0].probability + d.candidates[1].probability).toBeCloseTo(1, 10);
    expect(d.candidates[2].probability).toBe(0);
    expect(d.candidates[0].probability).toBeCloseTo(d.candidates[0].baseProbability / d.keptMass, 10);
  });

  it('top-p keeps the smallest prefix reaching p, and always at least one token', () => {
    const d = nextDistribution(logits, vocab, { temperature: 1, topK: 4, topP: 0.5 }, banned);
    const [a, b] = d.candidates;
    expect(a.baseProbability).toBeGreaterThan(0.5);
    expect(d.keptCount).toBe(1);
    expect(b.cutBy).toBe('top-p');
    const wide = nextDistribution(logits, vocab, { temperature: 1, topK: 4, topP: 0.85 }, banned);
    expect(wide.keptCount).toBe(2);
  });

  it('sampling only returns kept tokens, in proportion to probability', () => {
    const d = nextDistribution(logits, vocab, { temperature: 1, topK: 2, topP: 1 }, banned);
    expect(sampleCandidate(d, 0).token).toBe('a');
    expect(sampleCandidate(d, 0.9999).token).toBe('b');
    expect(sampleCandidate(d, d.candidates[0].probability - 1e-9).token).toBe('a');
    expect(sampleCandidate(d, d.candidates[0].probability + 1e-9).token).toBe('b');
  });
});
