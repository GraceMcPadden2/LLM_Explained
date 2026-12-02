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

describe('output chapter', () => {
  const outputOf = (session: Session) => buildChapters(session).find((c) => c.id === 'output')!;

  it('draws candidates from the real distribution and rebuilds when sampling or text change', () => {
    const session = new Session('the cat sat');
    const ch = outputOf(session);
    const scene = new Scene(ch.scene, { reducedMotion: false });
    scene.setProgress(1);
    const rows = () => scene.root.querySelectorAll('[aria-label^="Inspect candidate"]');
    expect(rows()).toHaveLength(12);
    const top = session.current.distribution.candidates[0];
    expect(scene.root.querySelector('svg')!.textContent).toContain(top.token.slice(0, 9));
    session.setSampling({ topK: 3 });
    scene.setProgress(13 / 17);
    expect(scene.root.querySelector('svg')!.textContent).toContain('kept 3');
    session.setText('a dog sat on the');
    scene.setProgress(0);
    expect(rows()).toHaveLength(12);
  });

  it('clicking a scene row selects the candidate', () => {
    const session = new Session('the cat sat');
    const scene = new Scene(outputOf(session).scene, { reducedMotion: false });
    scene.root.querySelector<SVGElement>('[aria-label^="Inspect candidate"]')!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(session.current.candidate).toBe(session.current.distribution.candidates[0].id);
  });

  it('panel controls update the session live and the list reflects top-k', () => {
    const session = new Session('the cat sat');
    const panel = outputOf(session).extra!();
    const set = (sel: string, v: string) => {
      const input = panel.querySelector<HTMLInputElement>(sel)!;
      input.value = v;
      input.dispatchEvent(new Event('input'));
    };
    set('input[id$="-t"]', '0.5');
    expect(session.current.sampling.temperature).toBe(0.5);
    set('input[id$="-k"]', '3');
    expect(panel.querySelectorAll('.output-row:not(.is-cut)')).toHaveLength(3);
    set('input[id$="-p"]', '0.05');
    expect(panel.querySelectorAll('.output-row:not(.is-cut)')).toHaveLength(1);
    expect(panel.textContent).toContain('not trained to convergence');
  });

  it('clicking a candidate shows its logit and probability computation', () => {
    const session = new Session('the cat sat');
    const panel = outputOf(session).extra!();
    panel.querySelector<HTMLButtonElement>('.output-row')!.click();
    const c = session.current.distribution.candidates[0];
    expect(panel.querySelector('.output-detail')!.textContent).toContain(c.logit.toFixed(3));
    expect(panel.querySelectorAll('.output-steps li')).toHaveLength(5);
    expect(panel.querySelector('.output-steps')!.textContent).toContain('Softmax');
    panel.querySelector<HTMLButtonElement>('.output-detail-close')!.click();
    expect(session.current.candidate).toBeNull();
  });

  it('generate appends the sampled token and updates the whole page', () => {
    const session = new Session('the cat sat');
    const panel = outputOf(session).extra!();
    const before = session.current.trace.tokens.length;
    const events: string[] = [];
    session.subscribe('text', () => events.push('text'));
    const top = session.current.distribution.candidates[0].token;
    const { piece } = session.generate(() => 0);
    expect(piece).toBe(top);
    expect(events).toEqual(['text']);
    expect(session.current.text).toBe('the cat sat' + piece.replaceAll('▁', ' '));
    expect(session.current.trace.tokens.length).toBeGreaterThanOrEqual(before);
    expect(panel.querySelector('.output-status')!.textContent).toContain('page has updated');
    expect(panel.querySelector('.output-context')!.textContent).toContain(session.current.text.slice(-10));
  });

  it('generate never exceeds the length limit and never picks unwritable tokens', () => {
    const session = new Session('the cat sat');
    for (let i = 0; i < 40; i++) {
      const { piece } = session.generate();
      const id = session.model.tokenizer.vocab.indexOf(piece);
      expect(session.unwritable.has(id)).toBe(false);
      expect(session.current.text.length).toBeLessThanOrEqual(48);
    }
  });
});
