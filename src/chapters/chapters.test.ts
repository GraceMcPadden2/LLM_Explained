// @vitest-environment jsdom
import { describe, expect, it } from 'vitest';
import { Scene } from '../engine/scene';
import { Session, tokenSpans } from '../session';
import { buildChapters, inputChapters } from './index';
import { wrapRows } from './shared';
import { createTokenDetail } from '../ui/tokenDetail';
import { sinusoidalPositions } from '../transformer';

describe('Session', () => {
  it('derives tokens, ids, embeddings and positions from the inference library', () => {
    const s = new Session('The cat sat');
    const { trace } = s.current;
    expect(trace.tokens.length).toBeGreaterThanOrEqual(3);
    expect(trace.tokenIds).toHaveLength(trace.tokens.length);
    expect(trace.positionalEncodings).toEqual(sinusoidalPositions(trace.tokens.length, trace.tokenEmbeddings[0].length));
    expect(s.model.weights.tokenEmbedding[trace.tokenIds[0]]).toEqual(trace.tokenEmbeddings[0]);
  });

  it('re-runs on text change, notifies, and falls back to the example when empty', () => {
    const s = new Session('hello');
    let n = 0;
    s.subscribe('text', () => n++);
    s.setText('the dog');
    expect(n).toBe(1);
    expect(s.current.trace.text).toBe('the dog');
    s.setText('   ');
    expect(s.current.usingExample).toBe(true);
    expect(s.current.trace.tokens.length).toBeGreaterThan(0);
  });

  it('keeps selection valid across text changes', () => {
    const s = new Session('the cat sat on the mat');
    s.select(4);
    expect(s.current.selected).toBe(4);
    s.setText('hi');
    expect(s.current.selected).toBeNull();
    s.select(99);
    expect(s.current.selected).toBeNull();
  });

  it('maps token pieces back to character ranges', () => {
    const s = new Session('The cat, sat');
    const spans = tokenSpans(s.model, 'The cat, sat');
    expect(spans.map((p) => p.piece)).toEqual(s.model.tokenizer.tokenize('The cat, sat'));
    const text = 'The cat, sat'.toLowerCase();
    for (const sp of spans) expect(text.slice(sp.start, sp.end)).toBe(sp.piece.replaceAll('▁', ''));
  });
});

describe('wrapRows', () => {
  it('wraps into centered rows', () => {
    const slots = wrapRows([100, 100, 100], 250, 10, 400);
    expect(slots.map((s) => s.row)).toEqual([0, 0, 1]);
    expect(slots[0].x).toBeCloseTo(400 - 105);
    expect(slots[2].x).toBeCloseTo(350);
  });
});

describe('input chapters', () => {
  it('render at any time and rebuild when the sentence changes', () => {
    const session = new Session('the cat sat');
    for (const c of inputChapters(session)) {
      const scene = new Scene(c.scene, { reducedMotion: false });
      scene.setProgress(1);
      const before = scene.root.querySelectorAll('svg *').length;
      session.setText('a much longer sentence about transformers and attention');
      scene.setProgress(0.5);
      expect(scene.root.querySelectorAll('svg *').length).not.toBe(before);
      session.setText('the cat sat');
    }
  });

  it('clicking a token selects it and the detail panel shows id, embedding and sum', () => {
    const session = new Session('the cat sat');
    const [tok] = inputChapters(session);
    const scene = new Scene(tok.scene, { reducedMotion: false });
    const panel = createTokenDetail(session);
    expect(panel.textContent).toContain('Click a token');
    scene.root.querySelector<SVGGElement>('[role=button]')!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(session.current.selected).toBe(0);
    const { trace } = session.current;
    expect(panel.textContent).toContain(String(trace.tokenIds[0]));
    expect(panel.querySelectorAll('.vec-block')).toHaveLength(3);
    const sumCells = [...panel.querySelectorAll('.vec-block')[2].querySelectorAll('li')].map((li) => li.textContent);
    expect(sumCells).toHaveLength(trace.embeddings[0].length);
    expect(Number(sumCells[0])).toBeCloseTo(trace.embeddings[0][0], 2);
    panel.querySelector<HTMLButtonElement>('.token-detail-close')!.click();
    expect(session.current.selected).toBeNull();
  });

  it('buildChapters keeps all nine chapter ids', () => {
    expect(buildChapters(new Session()).map((c) => c.id)).toHaveLength(9);
  });
});
