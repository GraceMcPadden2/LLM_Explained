/**
 * A small BPE tokenizer. The vocabulary is bundled: it is learned
 * deterministically from a short embedded corpus the first time it is needed,
 * so there is no external asset to load.
 *
 * Words are lower-cased, split on whitespace/punctuation, and each word gets a
 * leading "▁" marker so that word boundaries survive tokenization.
 */

export const WORD_MARK = '▁';
export const UNK = '<unk>';

export interface Tokenizer {
  vocab: string[];
  merges: [string, string][];
  encode(text: string): number[];
  /** Token strings (pieces) for a text. */
  tokenize(text: string): string[];
  decode(ids: number[]): string;
}

const CORPUS = `
the cat sat on the mat . the dog sat on the log . the quick brown fox jumps over the lazy dog .
a transformer reads a sequence of tokens and predicts the next token .
attention lets each token look at the tokens that came before it .
the model turns words into vectors , and the vectors into probabilities .
once upon a time there was a little robot who loved to learn .
she said that the weather was nice today , so they went to the park .
he wanted to know how the machine could understand language .
we can see that the model is learning to predict what comes next .
the king and the queen ruled the land with kindness and wisdom .
what is the meaning of this word in the sentence ?
large language models are trained on text from books , websites , and code .
the answer is simple : the next word depends on all the words before it .
every layer adds a little more meaning to each token in the sentence .
i think that you are right , but the other way also works .
paris is the capital of france and rome is the capital of italy .
the sun rises in the east and sets in the west .
one two three four five six seven eight nine ten .
hello world , this is a tiny model running in your browser .
`;

export const WORD_RE = /[a-z0-9]+|[^\sa-z0-9]/g;

function pretokenize(text: string): string[][] {
  const words = text.toLowerCase().match(WORD_RE) ?? [];
  return words.map((w) => [...(WORD_MARK + w)]);
}

function pairKey(a: string, b: string): string {
  return a + '\u0000' + b;
}

function applyMerge(symbols: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < symbols.length; i++) {
    if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(symbols[i]);
  }
  return out;
}

/** Learn `numMerges` BPE merges from a corpus. Deterministic (ties broken by first-seen order). */
export function trainBpe(corpus: string, numMerges: number): { vocab: string[]; merges: [string, string][] } {
  let words = pretokenize(corpus);
  const chars = new Set<string>();
  for (const w of words) for (const c of w) chars.add(c);
  // Always include a-z, digits and basic punctuation so unseen text still tokenizes.
  for (const c of 'abcdefghijklmnopqrstuvwxyz0123456789.,!?;:\'"-()') chars.add(c);
  chars.add(WORD_MARK);
  const vocab = [UNK, ...[...chars].sort()];
  const merges: [string, string][] = [];

  for (let m = 0; m < numMerges; m++) {
    const counts = new Map<string, { a: string; b: string; n: number }>();
    for (const w of words) {
      for (let i = 0; i < w.length - 1; i++) {
        const k = pairKey(w[i], w[i + 1]);
        const e = counts.get(k);
        if (e) e.n++;
        else counts.set(k, { a: w[i], b: w[i + 1], n: 1 });
      }
    }
    let best: { a: string; b: string; n: number } | null = null;
    for (const e of counts.values()) if (!best || e.n > best.n) best = e;
    if (!best || best.n < 2) break;
    merges.push([best.a, best.b]);
    vocab.push(best.a + best.b);
    const { a, b } = best;
    words = words.map((w) => applyMerge(w, a, b));
  }
  return { vocab, merges };
}

export function createTokenizer(corpus: string = CORPUS, numMerges = 180): Tokenizer {
  const { vocab, merges } = trainBpe(corpus, numMerges);
  const index = new Map(vocab.map((t, i) => [t, i]));
  const rank = new Map(merges.map(([a, b], i) => [pairKey(a, b), i]));

  const bpeWord = (chars: string[]): string[] => {
    let syms = chars;
    for (;;) {
      let bestRank = Infinity;
      let bestPair: [string, string] | null = null;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = rank.get(pairKey(syms[i], syms[i + 1]));
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestPair = [syms[i], syms[i + 1]];
        }
      }
      if (!bestPair) return syms;
      syms = applyMerge(syms, bestPair[0], bestPair[1]);
    }
  };

  const tokenize = (text: string) => pretokenize(text).flatMap(bpeWord);
  return {
    vocab,
    merges,
    tokenize,
    encode: (text) => tokenize(text).map((t) => index.get(t) ?? 0),
    decode: (ids) =>
      ids
        .map((i) => vocab[i] ?? UNK)
        .join('')
        .replaceAll(WORD_MARK, ' ')
        .trim(),
  };
}

let defaultTokenizer: Tokenizer | undefined;
/** Shared bundled tokenizer (built once). */
export function getDefaultTokenizer(): Tokenizer {
  return (defaultTokenizer ??= createTokenizer());
}
