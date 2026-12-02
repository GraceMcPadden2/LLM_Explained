import { describe, expect, it } from 'vitest';
import { Scene } from './scene';
import { activeChapterIndex, sectionProgress } from '../app';
import { chapters } from '../chapters';

const def = (calls: number[] = []) => ({
  title: 'T',
  duration: 10,
  steps: [{ time: 0, caption: 'one' }, { time: 5, caption: 'two' }],
  build: () => (t: number) => void calls.push(t),
});

describe('Scene', () => {
  it('renders captions and responds to step buttons', () => {
    const s = new Scene(def(), { reducedMotion: false });
    const text = () => s.root.querySelector('.scene-text')!.textContent;
    expect(text()).toBe('one');
    s.root.querySelector<HTMLButtonElement>('[data-act=forward]')!.click();
    expect(text()).toBe('two');
    s.root.querySelector<HTMLButtonElement>('[data-act=back]')!.click();
    expect(text()).toBe('one');
  });

  it('scrubs via the slider and via setProgress', () => {
    const calls: number[] = [];
    const s = new Scene(def(calls), { reducedMotion: false });
    const slider = s.root.querySelector<HTMLInputElement>('input[type=range]')!;
    slider.value = '500';
    slider.dispatchEvent(new Event('input'));
    expect(s.timeline.time).toBe(5);
    s.setProgress(0.2);
    expect(calls.at(-1)).toBe(2);
  });

  it('handles keyboard on the canvas', () => {
    const s = new Scene(def(), { reducedMotion: false });
    const canvas = s.root.querySelector('.scene-canvas')!;
    canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    expect(s.timeline.time).toBe(5);
    canvas.dispatchEvent(new KeyboardEvent('keydown', { key: ' ' }));
    expect(s.timeline.playing).toBe(true);
    s.destroy();
  });

  it('reduced motion hides play, never plays, and snaps to step end', () => {
    const calls: number[] = [];
    const s = new Scene(def(calls), { reducedMotion: true });
    const play = s.root.querySelector<HTMLButtonElement>('[data-act=play]')!;
    expect(play.hidden).toBe(true);
    s.root.querySelector('.scene-canvas')!.dispatchEvent(new KeyboardEvent('keydown', { key: ' ' }));
    expect(s.timeline.playing).toBe(false);
    expect(calls.at(-1)).toBe(5); // end of step 0
    s.timeline.stepForward();
    expect(calls.at(-1)).toBe(10); // end of step 1
  });
});

describe('chapters and scroll helpers', () => {
  it('has placeholder chapters for every topic', () => {
    expect(chapters.map((c) => c.id)).toEqual([
      'tokenization', 'embeddings', 'positional-encoding', 'attention', 'transformer-block', 'multi-head',
      'mlp', 'residual-layernorm', 'output', 'training',
    ]);
  });

  it('every chapter scene builds and renders at any time', () => {
    for (const c of chapters) {
      const s = new Scene(c.scene, { reducedMotion: false });
      for (const p of [0, 0.5, 1]) s.setProgress(p);
      expect(s.root.querySelector('svg')).not.toBeNull();
    }
  });

  it('picks the active chapter and scroll progress', () => {
    expect(activeChapterIndex([-900, -100, 300, 900], 200)).toBe(1);
    expect(activeChapterIndex([500, 900], 200)).toBe(0);
    expect(sectionProgress(0, 2000, 1000)).toBe(0);
    expect(sectionProgress(-500, 2000, 1000)).toBe(0.5);
    expect(sectionProgress(-5000, 2000, 1000)).toBe(1);
  });
});
