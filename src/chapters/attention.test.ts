import { describe, expect, it } from 'vitest';
import { createModel, forward } from '../transformer';
import { Scene } from '../engine/scene';
import { computeAttention } from './attention-data';
import { detailHtml, num } from './attention-detail';
import { DURATION, STEP_TIMES, attentionScene, cellLook, divColor, stepAt } from './attention';

describe('computeAttention (data from the inference library)', () => {
  const text = 'the dog sat on the log';
  const d = computeAttention(text);
  const trace = forward(createModel(), text);

  it('matches the library trace for the first head of layer 1', () => {
    expect(d.tokens.join('')).toBe('thedogsatonthelog'.slice(0, d.tokens.join('').length));
    expect(d.n).toBe(Math.min(trace.tokens.length, 8));
    expect(d.weights).toEqual(trace.layers[0].attentionWeights[0].slice(0, d.n).map((r) => r.slice(0, d.n)));
    expect(d.output).toEqual(trace.layers[0].headOutputs[0].slice(0, d.n));
  });

  it('derived stages agree with the library scores and softmax', () => {
    for (let i = 0; i < d.n; i++) {
      for (let j = 0; j < d.n; j++) {
        if (d.allowed[i][j]) expect(d.masked[i][j]).toBeCloseTo(d.scaled[i][j], 9);
        else expect(d.masked[i][j]).toBe(-Infinity);
        expect(d.scaled[i][j]).toBeCloseTo(d.raw[i][j] / Math.sqrt(d.dK), 9);
      }
      expect(d.weights[i].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
    }
  });

  it('caps the token count but stays exact (causal prefix)', () => {
    const long = computeAttention('the quick brown fox jumps over the lazy dog and the cat sat', 4);
    expect(long.n).toBe(4);
    expect(long.weights[3].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
  });
});

describe('detailHtml', () => {
  const d = computeAttention('the dog sat on the log');
  const sel = { row: 2, col: 1, dim: 0, block: 'q' as const };

  it('shows the real numbers for every step', () => {
    expect(detailHtml(d, sel, 0)).toContain(num(d.q[2][0]));
    expect(detailHtml(d, sel, 1)).toContain(num(d.raw[2][1]));
    expect(detailHtml(d, sel, 2)).toContain(num(d.scaled[2][1]));
    expect(detailHtml(d, sel, 3)).toContain('stays');
    expect(detailHtml(d, { ...sel, col: 4 }, 3)).toContain('−∞');
    expect(detailHtml(d, sel, 4)).toContain(num(d.weights[2][1], 3));
    expect(detailHtml(d, sel, 5)).toContain('Weighted sum');
  });

  it('escapes token text', () => {
    const evil = { ...d, tokens: d.tokens.map(() => '<b>') };
    expect(detailHtml(evil, sel, 1)).not.toContain('<b>');
  });
});

describe('helpers', () => {
  it('finds steps and colours', () => {
    expect(stepAt(0)).toBe(0);
    expect(stepAt(STEP_TIMES[3] + 0.1)).toBe(3);
    expect(stepAt(DURATION)).toBe(5);
    expect(divColor(0, 1)).toBe('#151922');
  });
  it('cellLook starts blank and ends with the final text', () => {
    const stages = [{ start: 1, dur: 1, fill: () => '#58c4dd', text: () => 'x' }];
    expect(cellLook(stages, 0, 0, 0).text).toBe('');
    expect(cellLook(stages, 3, 0, 0)).toEqual({ fill: '#58c4dd', text: 'x' });
  });
});

describe('attention scene', () => {
  const make = () => new Scene(attentionScene(), { reducedMotion: false });
  const math = (s: Scene) => s.root.querySelector('.attn-math')!.innerHTML;

  it('scrubs to every step without error and shows step captions', () => {
    const s = make();
    STEP_TIMES.forEach((t, i) => {
      s.timeline.seek(t + 3, true);
      expect(s.root.querySelector('.scene-step')!.textContent).toBe(`Step ${i + 1} of 6`);
      expect(math(s).length).toBeGreaterThan(20);
    });
    for (let p = 0; p <= 1; p += 0.05) s.setProgress(p);
  });

  it('explains the causal mask and the 1/sqrt(d_k) scale in captions', () => {
    const caps = attentionScene().steps.map((x) => x.caption).join(' ');
    expect(caps).toMatch(/√d_k/);
    expect(caps).toMatch(/causal mask/i);
    expect(caps).toMatch(/−∞/);
  });

  it('clicking a token selects its row, shows live arcs and weights', () => {
    const s = make();
    s.timeline.seek(26, true);
    const pills = s.root.querySelectorAll<SVGGElement>('g[role=button]');
    const n = pills.length / 2;
    const target = pills[2]; // third token in the strip
    target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(target.getAttribute('aria-pressed')).toBe('true');
    const visibleArcs = [...s.root.querySelectorAll('path[stroke-linecap=round]')].filter((p) => p.getAttribute('opacity') !== '0');
    const d = computeAttention('the dog sat on the log');
    // One arc per earlier token with non-negligible weight; never itself, never the future.
    expect(visibleArcs.length).toBe(d.weights[2].filter((w, k) => k !== 2 && w > 0.001).length);
    expect(visibleArcs.length).toBeGreaterThan(0);
    expect(n).toBeGreaterThanOrEqual(3);
    expect(math(s)).toContain('Softmax across the row');
  });

  it('clicking a matrix cell updates the detail panel', () => {
    const s = make();
    s.timeline.seek(8.5, true);
    const rects = s.root.querySelectorAll<SVGRectElement>('rect.attn-click');
    // The cell grid comes after the Q/K/V rects; click one matrix cell near the end of the list.
    const cell = [...rects].find((r) => r.getAttribute('width') === '41')!; // matrix cells are 41 wide
    cell.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(math(s)).toContain('Score');
    const sel = s.root.querySelector<HTMLSelectElement>('.attn-key')!;
    sel.value = '0';
    sel.dispatchEvent(new Event('change'));
    expect(math(s)).toContain('(key)');
  });

  it('runs on a custom sentence', () => {
    const s = make();
    const input = s.root.querySelector<HTMLInputElement>('#attn-input')!;
    input.value = 'the dog sat on the log';
    s.root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    s.timeline.seek(25, true);
    expect(s.root.querySelectorAll('g[role=button]').length).toBeGreaterThan(0);
    input.value = '   ';
    s.root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    expect(s.root.querySelector('.attn-status')!.textContent).toMatch(/at least one word/);
  });
});
