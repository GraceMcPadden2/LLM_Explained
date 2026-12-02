/**
 * Turning a logit vector into a next token: temperature, softmax, top-k, top-p
 * and sampling. Pure functions so every number the page shows can be tested.
 */

export interface SamplingSettings {
  /** Divides the logits before softmax; < 1 sharpens, > 1 flattens. Must be > 0. */
  temperature: number;
  /** Keep only the k most likely tokens. */
  topK: number;
  /** Then keep the smallest set of those whose probability adds up to at least p (1 = off). */
  topP: number;
}

export const DEFAULT_SAMPLING: SamplingSettings = { temperature: 1, topK: 10, topP: 1 };
export const TEMPERATURE_RANGE = { min: 0.1, max: 2.5, step: 0.05 } as const;
export const TOP_P_RANGE = { min: 0.05, max: 1, step: 0.01 } as const;

export interface Candidate {
  id: number;
  token: string;
  /** Raw logit z from the unembedding. */
  logit: number;
  /** z / T. */
  scaled: number;
  /** e^((z − z_max) / T): softmax numerator, shifted by the largest logit for numerical stability. */
  shiftedExp: number;
  /** softmax(z / T) over the whole vocabulary, before top-k / top-p. */
  baseProbability: number;
  /** 0 = most likely. */
  rank: number;
  kept: boolean;
  /** Why a token was dropped (null when kept). */
  cutBy: 'top-k' | 'top-p' | null;
  /** Probability after truncation and renormalization (0 when cut). Sampling uses this. */
  probability: number;
}

export interface Distribution {
  settings: SamplingSettings;
  /** Every eligible token, most likely first. */
  candidates: Candidate[];
  /** z_max / T: the shift subtracted inside the exponentials. */
  maxScaled: number;
  /** Σ e^((z_j − z_max)/T) over the whole vocabulary: the softmax denominator. */
  normalizer: number;
  keptCount: number;
  /** Sum of baseProbability over kept tokens; the renormalization divisor. */
  keptMass: number;
}

export function clampSettings(s: Partial<SamplingSettings> & SamplingSettings, vocabSize: number): SamplingSettings {
  const clamp = (v: number, lo: number, hi: number, fallback: number) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback);
  return {
    temperature: clamp(s.temperature, TEMPERATURE_RANGE.min, TEMPERATURE_RANGE.max, DEFAULT_SAMPLING.temperature),
    topK: Math.round(clamp(s.topK, 1, Math.max(1, vocabSize), DEFAULT_SAMPLING.topK)),
    topP: clamp(s.topP, TOP_P_RANGE.min, TOP_P_RANGE.max, DEFAULT_SAMPLING.topP),
  };
}

/**
 * Next-token distribution for one logit vector.
 * `banned` token ids (e.g. <unk>, which cannot be written back as text) get probability 0.
 */
export function nextDistribution(
  logits: number[],
  vocab: string[],
  settings: SamplingSettings,
  banned: ReadonlySet<number> = new Set(),
): Distribution {
  const T = settings.temperature;
  if (!(T > 0)) throw new Error('temperature must be > 0');
  const eligible = logits.map((_, id) => id).filter((id) => !banned.has(id));
  if (eligible.length === 0) throw new Error('no eligible tokens');
  const zMax = Math.max(...eligible.map((id) => logits[id]));
  const shifted = new Map(eligible.map((id) => [id, Math.exp((logits[id] - zMax) / T)]));
  let normalizer = 0;
  for (const e of shifted.values()) normalizer += e;

  const sorted = eligible
    .map((id) => ({ id, base: shifted.get(id)! / normalizer }))
    .sort((a, b) => b.base - a.base || a.id - b.id);

  // top-k first, then top-p over what is left (renormalized), as most libraries do.
  const k = Math.max(1, Math.min(Math.round(settings.topK), sorted.length));
  const kMass = sorted.slice(0, k).reduce((s, c) => s + c.base, 0);
  let keep = 0;
  let cum = 0;
  while (keep < k) {
    cum += sorted[keep].base / kMass;
    keep++;
    if (cum >= settings.topP - 1e-12) break;
  }
  const keptMass = sorted.slice(0, keep).reduce((s, c) => s + c.base, 0);

  const candidates: Candidate[] = sorted.map(({ id, base }, rank) => {
    const kept = rank < keep;
    return {
      id,
      token: vocab[id],
      logit: logits[id],
      scaled: logits[id] / T,
      shiftedExp: shifted.get(id)!,
      baseProbability: base,
      rank,
      kept,
      cutBy: kept ? null : rank >= k ? 'top-k' : 'top-p',
      probability: kept ? base / keptMass : 0,
    };
  });
  return { settings, candidates, maxScaled: zMax / T, normalizer, keptCount: keep, keptMass };
}

/** Draw one candidate. `u` is uniform in [0, 1). Only kept tokens can be drawn. */
export function sampleCandidate(dist: Distribution, u: number): Candidate {
  const kept = dist.candidates.slice(0, dist.keptCount);
  let acc = 0;
  for (const c of kept) {
    acc += c.probability;
    if (u < acc) return c;
  }
  return kept[kept.length - 1];
}

/** Token ids that cannot be appended to the sentence as visible text. */
export function unwritableIds(vocab: string[], unk: string, wordMark: string): Set<number> {
  const out = new Set<number>();
  vocab.forEach((t, id) => {
    if (t === unk || t.replaceAll(wordMark, '').trim() === '') out.add(id);
  });
  return out;
}

export function formatProbability(p: number): string {
  if (p === 0) return '0%';
  const pct = p * 100;
  return pct < 0.1 ? '<0.1%' : pct < 10 ? `${pct.toFixed(1)}%` : `${pct.toFixed(0)}%`;
}
