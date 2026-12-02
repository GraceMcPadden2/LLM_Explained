import { describe, expect, it } from 'vitest';
import { formatHash, parseHash } from './route';
import { DEFAULT_TEXT, MAX_TEXT_LENGTH } from './session';

describe('hash routes', () => {
  it('parses a chapter alone, a sentence alone, and both', () => {
    expect(parseHash('#attention')).toEqual({ chapter: 'attention', text: null });
    expect(parseHash('#?t=Hello+world')).toEqual({ chapter: '', text: 'Hello world' });
    expect(parseHash('#mlp?t=a%20b%26c')).toEqual({ chapter: 'mlp', text: 'a b&c' });
    expect(parseHash('')).toEqual({ chapter: '', text: null });
  });

  it('round-trips awkward sentences', () => {
    for (const t of ['I ❤ cats & dogs?', 'a=b#c', '  spaced  ']) {
      expect(parseHash(formatHash('output', t))).toEqual({ chapter: 'output', text: t });
    }
  });

  it('omits the default and empty sentence, and truncates long ones', () => {
    expect(formatHash('training', DEFAULT_TEXT)).toBe('#training');
    expect(formatHash('', '')).toBe('');
    expect(parseHash(`#x?t=${'a'.repeat(200)}`).text).toHaveLength(MAX_TEXT_LENGTH);
  });

  it('survives malformed escapes', () => {
    expect(parseHash('#%E0%A4%A').chapter).toBe('%E0%A4%A');
  });
});
