import { describe, expect, it, vi } from 'vitest';
import { Timeline } from './timeline';
import { applyTweens, mixColor, tweenValue } from './svg';
import { easeInOut, segment } from './easing';

const mk = () => new Timeline(10, [
  { time: 4, caption: 'b' },
  { time: 0, caption: 'a' },
  { time: 7, caption: 'c' },
]);

describe('Timeline', () => {
  it('rejects non-positive durations and sorts steps', () => {
    expect(() => new Timeline(0)).toThrow();
    expect(mk().steps.map((s) => s.caption)).toEqual(['a', 'b', 'c']);
  });

  it('ticks only while playing and stops at the end', () => {
    const t = mk();
    t.tick(1);
    expect(t.time).toBe(0);
    t.play();
    t.tick(3);
    expect(t.time).toBe(3);
    t.tick(100);
    expect(t.time).toBe(10);
    expect(t.playing).toBe(false);
    expect(t.ended).toBe(true);
  });

  it('replays from the start when played at the end', () => {
    const t = mk();
    t.seek(10);
    t.play();
    expect(t.time).toBe(0);
    expect(t.playing).toBe(true);
  });

  it('clamps seeks and supports progress seeking', () => {
    const t = mk();
    t.seek(-5);
    expect(t.time).toBe(0);
    t.seek(99);
    expect(t.time).toBe(10);
    t.seekProgress(0.5);
    expect(t.time).toBe(5);
    expect(t.progress).toBe(0.5);
  });

  it('pauses on scrub when asked', () => {
    const t = mk();
    t.play();
    t.seek(2, true);
    expect(t.playing).toBe(false);
  });

  it('computes the current step index', () => {
    const t = mk();
    expect(t.stepIndex).toBe(0);
    t.seek(4);
    expect(t.stepIndex).toBe(1);
    t.seek(6.9);
    expect(t.stepIndex).toBe(1);
    t.seek(10);
    expect(t.stepIndex).toBe(2);
    expect(new Timeline(5, [{ time: 1, caption: 'x' }]).stepIndex).toBe(-1);
  });

  it('steps forward and back across marks, pausing', () => {
    const t = mk();
    t.play();
    t.stepForward();
    expect(t.time).toBe(4);
    expect(t.playing).toBe(false);
    t.stepForward();
    expect(t.time).toBe(7);
    t.stepForward();
    expect(t.time).toBe(10);
    t.stepBack();
    expect(t.time).toBe(7);
    t.seek(5);
    t.stepBack();
    expect(t.time).toBe(4);
    t.stepBack();
    expect(t.time).toBe(0);
    t.stepBack();
    expect(t.time).toBe(0);
  });

  it('reports step end times', () => {
    const t = mk();
    expect(t.stepEnd(0)).toBe(4);
    expect(t.stepEnd(2)).toBe(10);
  });

  it('notifies subscribers until unsubscribed', () => {
    const t = mk();
    const fn = vi.fn();
    const off = t.subscribe(fn);
    t.seek(1);
    expect(fn).toHaveBeenCalledTimes(1);
    expect(fn.mock.calls[0][0].time).toBe(1);
    off();
    t.seek(2);
    expect(fn).toHaveBeenCalledTimes(1);
  });
});

describe('tweens and easing', () => {
  it('segment clamps and eases', () => {
    expect(segment(0, 1, 2)).toBe(0);
    expect(segment(5, 1, 2)).toBe(1);
    expect(segment(2, 1, 2)).toBeCloseTo(easeInOut(0.5));
    expect(segment(1, 1, 0)).toBe(1);
  });

  it('applyTweens is a pure function of time (scrub-safe)', () => {
    let v = -1;
    const tw = [tweenValue(1, 2, 0, 100, (x) => (v = x), (p) => p)];
    applyTweens(tw, 0);
    expect(v).toBe(0);
    applyTweens(tw, 2);
    expect(v).toBe(50);
    applyTweens(tw, 9);
    expect(v).toBe(100);
    applyTweens(tw, 1.5);
    expect(v).toBe(25);
  });

  it('mixColor interpolates hex colors', () => {
    expect(mixColor('#000000', '#ffffff', 0.5)).toBe('#808080');
    expect(mixColor('#102030', '#102030', 0.3)).toBe('#102030');
  });
});
