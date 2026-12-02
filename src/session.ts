import { type ForwardTrace, type Model, WORD_RE, createModel, forward } from './transformer';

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
}

type Kind = 'text' | 'selection';
type Listener = () => void;

/** Shared state for the whole page: one sentence, one trace from the inference library, one selected token. */
export class Session {
  readonly model: Model;
  private state: SessionState;
  private listeners: Record<Kind, Set<Listener>> = { text: new Set(), selection: new Set() };

  constructor(initialText: string = DEFAULT_TEXT, model: Model = createModel()) {
    this.model = model;
    this.state = this.compute(initialText, null);
  }

  get current(): SessionState {
    return this.state;
  }

  /** Number of tokens drawn in scenes. */
  get visibleCount(): number {
    return Math.min(this.state.trace.tokens.length, MAX_VISIBLE_TOKENS);
  }

  setText(text: string): void {
    const clipped = text.slice(0, MAX_TEXT_LENGTH);
    if (clipped === this.state.text) return;
    const prev = this.state.selected;
    const next = this.compute(clipped, prev);
    this.state = next;
    this.emit('text');
    if (prev !== next.selected) this.emit('selection');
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

  private compute(text: string, selected: number | null): SessionState {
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
    };
  }
}

let shared: Session | undefined;
/** Lazily created page-wide session. */
export function getSession(): Session {
  return (shared ??= new Session());
}
