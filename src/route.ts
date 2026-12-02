import { DEFAULT_TEXT, MAX_TEXT_LENGTH } from './session';

/** What a shareable URL hash says: which chapter to open and which sentence to run. */
export interface Route {
  /** Chapter id, or '' for the top of the page. */
  chapter: string;
  /** Sentence typed by the visitor, or null to keep whatever is there. */
  text: string | null;
}

/** Parse `#chapter?t=sentence` (either part optional). Never throws on malformed input. */
export function parseHash(hash: string): Route {
  const raw = hash.replace(/^#/, '');
  const q = raw.indexOf('?');
  const idPart = q === -1 ? raw : raw.slice(0, q);
  const query = q === -1 ? '' : raw.slice(q + 1);
  let text: string | null = null;
  try {
    const t = new URLSearchParams(query).get('t');
    if (t !== null) text = t.slice(0, MAX_TEXT_LENGTH);
  } catch {
    text = null;
  }
  let chapter = idPart;
  try {
    chapter = decodeURIComponent(idPart);
  } catch {
    /* keep the raw id */
  }
  return { chapter, text };
}

/** Build the hash for a chapter and sentence. The default or empty sentence is left out to keep URLs short. */
export function formatHash(chapter: string, text: string | null): string {
  const keep = text !== null && text.trim() !== '' && text !== DEFAULT_TEXT;
  const query = keep ? `?${new URLSearchParams({ t: text }).toString()}` : '';
  const out = `${chapter}${query}`;
  return out ? `#${out}` : '';
}
