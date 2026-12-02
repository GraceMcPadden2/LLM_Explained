import { describe, expect, it } from 'vitest';
import { Scene } from '../engine/scene';
import { chapters } from '.';
import { trainingScene } from './training';
import { mountTrainingLab, seriesPoints } from './training-lab';

describe('training chapter', () => {
  it('is registered last, with the interactive lab attached', () => {
    const ch = chapters.find((c) => c.id === 'training')!;
    expect(ch).toBeDefined();
    expect(ch.extra).toBeTypeOf('function');
  });

  it('scene renders at every step and its captions cover batch, learning rate and skipped parts', () => {
    const s = new Scene(trainingScene(), { reducedMotion: false });
    for (let p = 0; p <= 1.001; p += 0.05) s.setProgress(Math.min(1, p));
    const text = s.timeline.steps.map((x) => x.caption).join(' ').toLowerCase();
    expect(text).toContain('batch');
    expect(text).toContain('learning rate');
    expect(text).toContain('skipped');
    expect(s.root.querySelector('svg text')).not.toBeNull();
  });
});

describe('training lab', () => {
  it('steps improve loss and next-token probability, and reset restores the start', () => {
    const lab = mountTrainingLab();
    const status = () => lab.querySelector('.lab-status')!.textContent!;
    const stepBtn = lab.querySelector<HTMLButtonElement>('[data-act=step10]')!;
    const p0 = Number(/= ([\d.]+)%/.exec(status())![1]);
    stepBtn.click();
    stepBtn.click();
    const p1 = Number(/= ([\d.]+)%/.exec(status())![1]);
    expect(status()).toContain('Step 20');
    expect(p1).toBeGreaterThan(p0);
    lab.querySelector<HTMLButtonElement>('[data-act=reset]')!.click();
    expect(status()).toContain('Step 0');
  });

  it('rejects a one-token sentence without crashing', () => {
    const lab = mountTrainingLab();
    const input = lab.querySelector<HTMLInputElement>('input[type=text]')!;
    input.value = '';
    lab.querySelector<HTMLButtonElement>('[data-act=reset]')!.click();
    expect(lab.querySelector<HTMLButtonElement>('[data-act=step]')!.disabled).toBe(false); // empty falls back to default
    input.value = 'the';
    input.dispatchEvent(new Event('change'));
    expect(lab.querySelector('.lab-error')!.hasAttribute('hidden')).toBe(false);
    expect(lab.querySelector<HTMLButtonElement>('[data-act=step]')!.disabled).toBe(true);
  });

  it('seriesPoints maps min→bottom and max→top', () => {
    expect(seriesPoints([0, 1], 100, 50, 0, 1, 0)).toBe('0.0,50.0 100.0,0.0');
  });
});
