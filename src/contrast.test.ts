import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';

const css = readFileSync('src/theme.css', 'utf8');
const token = (name: string) => css.match(new RegExp(`--${name}:\\s*(#[0-9a-fA-F]{6})`))![1];

function luminance(hex: string): number {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
export function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

describe('theme contrast (WCAG AA, 4.5:1 for text)', () => {
  const text = ['color-text', 'color-text-muted', 'color-blue', 'color-yellow', 'color-red', 'color-green'];
  const surfaces = ['color-bg', 'color-surface'];
  for (const t of text) for (const s of surfaces) {
    it(`${t} on ${s}`, () => expect(contrast(token(t), token(s))).toBeGreaterThanOrEqual(4.5));
  }
  it('dark text on the blue and yellow buttons', () => {
    expect(contrast(token('color-bg'), token('color-blue'))).toBeGreaterThanOrEqual(4.5);
    expect(contrast('#000000', token('color-yellow'))).toBeGreaterThanOrEqual(4.5);
  });
  it('focus ring and borders are visible (3:1)', () => {
    expect(contrast(token('color-yellow'), token('color-bg'))).toBeGreaterThanOrEqual(3);
  });
});
