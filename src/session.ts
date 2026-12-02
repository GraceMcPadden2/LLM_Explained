import { type ForwardTrace, type Model, UNK, WORD_MARK, WORD_RE, createModel, forward } from './transformer';
import {
  DEFAULT_SAMPLING,
  type Distribution,
  type SamplingSettings,
  clampSettings,
  nextDistribution,
  sampleCandidate,
  unwritableIds,
} from './sampling/sampling';

export const DEFAULT_TEXT = 'The cat sat on the mat.';
/** Longest sentence the input accepts (characters). */
export const MAX_TEXT_LENGTH = 48;
/** Tokens drawn in the animated scenes; the trace itself can be longer. */
export const MAX_VISIBLE_TOKENS = 12;

export interface TokenSpan {
  /** Piece as the tokenizer emitted it (lower-cased, word-initial pieces start with ▁). */
  piece: string;
  /** Character range in the typed sentence that this piece came from. */
  start: number;
  end: number;
}

/**
 * Locate each token piece in the original sentence. Mirrors the tokenizer's
 * pre-tokenization (lower-case, split on word/punctuation) and walks each word's
 * pieces so the animation can launch a token from where it sits in the text.
 */
export function tokenSpans(model: Model, text: string): TokenSpan[] {
  const lower = text.toLowerCase();
  const spans: TokenSpan[] = [];
  for (const m of lower.matchAll(WORD_RE)) {
    let offset = m.index ?? 0;
    for (const piece of model.tokenizer.tokenize(m[0])) {
      const len = [...piece].filter((c) => c !== '▁').length;
      spans.push({ piece, start: offset, end: offset + len });
      offset += len;
    }
  }
  return spans;
}

export interface SessionState {
  /** What the visitor typed. */
  text: string;
  /** What is actually run through the model (falls back to the example when empty). */
  effectiveText: string;
  usingExample: boolean;
  trace: ForwardTrace;
  spans: TokenSpan[];
  /** Index of the clicked token, or null. */
  selected: number | null;
  /** Temperature / top-k / top-p used for the next-token distribution. */
  sampling: SamplingSettings;
  /** Next-token distribution after the last position, with the sampling settings applied. */
  distribution: Distribution;
  /** Vocabulary id of the clicked next-token candidate, or null. */
  candidate: number | null;
  /** The token most recently appended by "generate", cleared when the visitor edits the text. */
  generated: { piece: string; probability: number; trimmed: boolean } | null;
}

export type Kind = 'text' | 'selection' | 'sampling' | 'candidate';
type Listener = () => void;

/** Shared state for the whole page: one sentence, one trace from the inference library, one selected token. */
export class Session {
  readonly model: Model;
  private state: SessionState;
  private listeners: Record<Kind, Set<Listener>> = { text: new Set(), selection: new Set(), sampling: new Set(), candidate: new Set() };
  /** Tokens that cannot be written back into the sentence (<unk>, bare word marks); never sampled. */
  readonly unwritable: ReadonlySet<number>;

  constructor(initialText: string = DEFAULT_TEXT, model: Model = createModel()) {
    this.model = model;
    this.unwritable = unwritableIds(model.tokenizer.vocab, UNK, WORD_MARK);
    this.state = this.compute(initialText, null, DEFAULT_SAMPLING, null);
  }

  get current(): SessionState {
    return this.state;
  }

  /** Number of tokens drawn in scenes. */
  get visibleCount(): number {
    return Math.min(this.state.trace.tokens.length, MAX_VISIBLE_TOKENS);
  }

  setText(text: string): void {
    this.applyText(text.slice(0, MAX_TEXT_LENGTH), null);
  }

  private applyText(text: string, generated: SessionState['generated']): void {
    if (text === this.state.text && !generated) return;
    const { selected, sampling, candidate } = this.state;
    const next = this.compute(text, selected, sampling, generated, generated ? null : candidate);
    this.state = next;
    this.emit('text');
    if (selected !== next.selected) this.emit('selection');
    if (candidate !== next.candidate) this.emit('candidate');
  }

  /** Change temperature / top-k / top-p; values are clamped to their valid ranges. */
  setSampling(patch: Partial<SamplingSettings>): void {
    const sampling = clampSettings({ ...this.state.sampling, ...patch }, this.model.tokenizer.vocab.length);
    const cur = this.state.sampling;
    if (sampling.temperature === cur.temperature && sampling.topK === cur.topK && sampling.topP === cur.topP) return;
    this.state = { ...this.state, sampling, distribution: this.distributionFor(this.state.trace, sampling) };
    this.emit('sampling');
  }

  /** Click a next-token candidate (vocabulary id); clicking it again clears it. */
  selectCandidate(id: number | null): void {
    const valid = id !== null && this.state.distribution.candidates.some((c) => c.id === id) ? id : null;
    const next = valid === this.state.candidate ? null : valid;
    if (next === this.state.candidate) return;
    this.state = { ...this.state, candidate: next };
    this.emit('candidate');
  }

  /**
   * Sample the next token from the current distribution and append it to the
   * sentence. `rand` returns a uniform number in [0, 1). When the sentence would
   * exceed the length limit the oldest words are dropped from the front.
   */
  generate(rand: () => number = Math.random): { piece: string; probability: number } {
    const c = sampleCandidate(this.state.distribution, rand());
    const added = c.token.replaceAll(WORD_MARK, ' ');
    let text = (this.state.usingExample ? this.state.effectiveText : this.state.text) + added;
    let trimmed = false;
    while (text.length > MAX_TEXT_LENGTH) {
      const cut = text.search(/\s\S/);
      text = cut >= 0 ? text.slice(cut + 1) : text.slice(text.length - MAX_TEXT_LENGTH);
      trimmed = true;
    }
    this.applyText(text, { piece: c.token, probability: c.probability, trimmed });
    return { piece: c.token, probability: c.probability };
  }

  select(index: number | null): void {
    const i = index !== null && index >= 0 && index < this.visibleCount ? index : null;
    if (i === this.state.selected) return;
    this.state = { ...this.state, selected: i };
    this.emit('selection');
  }

  subscribe(kind: Kind, fn: Listener): () => void {
    this.listeners[kind].add(fn);
    return () => this.listeners[kind].delete(fn);
  }

  private emit(kind: Kind): void {
    this.listeners[kind].forEach((fn) => fn());
  }

  private distributionFor(trace: ForwardTrace, sampling: SamplingSettings): Distribution {
    return nextDistribution(trace.logits[trace.logits.length - 1], this.model.tokenizer.vocab, sampling, this.unwritable);
  }

  private compute(
    text: string,
    selected: number | null,
    sampling: SamplingSettings,
    generated: SessionState['generated'],
    candidate: number | null = null,
  ): SessionState {
    const effectiveText = text.trim() ? text : DEFAULT_TEXT;
    const trace = forward(this.model, effectiveText);
    const spans = tokenSpans(this.model, effectiveText).slice(0, trace.tokens.length);
    const visible = Math.min(trace.tokens.length, MAX_VISIBLE_TOKENS);
    return {
      text,
      effectiveText,
      usingExample: effectiveText !== text,
      trace,
      spans,
      selected: selected !== null && selected < visible ? selected : null,
      sampling,
      distribution: this.distributionFor(trace, sampling),
      candidate,
      generated,
    };
  }
}

let shared: Session | undefined;
/** Lazily created page-wide session. */
export function getSession(): Session {
  return (shared ??= new Session());
}
