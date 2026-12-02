import { describe, expect, it } from 'vitest';
import { Scene } from '../engine/scene';
import { chapters } from './index';
import { blockData, histogram, mean, normalize, variance } from './blockData';
import { multiHeadScene } from './multiHead';
import { mlpScene } from './mlp';
import { residualScene } from './residual';
import { blockOverviewScene } from './blockOverview';

const make = (def: ReturnType<typeof mlpScene>) => new Scene(def, { reducedMotion: false });
const pressed = (s: Scene, legend: string, label: string) => {
  const group = s.root.querySelector(`[role=group][aria-label="${legend}"]`)!;
  const btn = [...group.querySelectorAll('button')].find((b) => b.textContent === label)!;
  btn.click();
};

describe('block data', () => {
  it('layer norm helper matches the inference library', () => {
    const { trace } = blockData();
    const lt = trace.layers[0];
    const t = trace.tokens.length - 1;
    normalize(lt.residualAfterAttention[t]).forEach((v, j) => expect(v).toBeCloseTo(lt.ln2[t][j], 6));
    expect(mean(lt.ln2[t])).toBeCloseTo(0, 6);
    expect(variance(lt.ln2[t])).toBeCloseTo(1, 3);
  });

  it('histogram counts every value, clamping outliers into the edge bins', () => {
    const h = histogram([-10, 0, 0.1, 10], 5, 1);
    expect(h.reduce((a, b) => a + b, 0)).toBe(4);
    expect(h[0]).toBe(1);
    expect(h[4]).toBe(1);
  });

  it('MLP expands 4× per the library trace', () => {
    const { model, trace } = blockData();
    expect(trace.layers[0].mlpPreActivation[0].length).toBe(4 * model.config.dModel);
  });
});

describe('chapter wiring', () => {
  it('uses real scenes for the block chapters', () => {
    const ids = chapters.map((c) => c.id);
    expect(ids).toContain('transformer-block');
    for (const id of ['transformer-block', 'multi-head', 'mlp', 'residual-layernorm']) {
      const c = chapters.find((x) => x.id === id)!;
      expect(c.scene.steps.length).toBeGreaterThanOrEqual(4);
      expect(c.scene.steps.every((s) => s.caption.length > 40)).toBe(true);
    }
  });
});

describe('multi-head scene', () => {
  it('head selector changes the large pattern to that head\'s attention weights', () => {
    const { model, trace } = blockData();
    const s = make(multiHeadScene());
    s.setProgress(0.5);
    const cells = () => [...s.root.querySelectorAll('svg > g:first-of-type rect')].map((r) => r.getAttribute('fill'));
    const before = cells();
    pressed(s, 'Head', '3');
    expect(cells()).not.toEqual(before);
    expect(model.config.nHeads).toBeGreaterThan(2);
    expect(s.root.querySelectorAll('[aria-label=Head] button')).toHaveLength(model.config.nHeads);
    expect(trace.layers[0].attentionWeights).toHaveLength(model.config.nHeads);
  });

  it('renders at every point in time without throwing, including after changing selections', () => {
    const s = make(multiHeadScene());
    for (const p of [0, 0.3, 0.6, 1, 0.2]) s.setProgress(p);
    pressed(s, 'Layer', '2');
    pressed(s, 'Token', 'dog');
    s.setProgress(0.9);
    expect(s.root.querySelectorAll('[aria-pressed=true]')).toHaveLength(3);
  });
});

describe('mlp scene', () => {
  it('morphs the neuron heatmap with GELU and responds to token selection', () => {
    const s = make(mlpScene());
    s.setProgress(0.3);
    const fills = () => [...s.root.querySelectorAll('svg rect')].map((r) => r.getAttribute('fill')).join();
    const pre = fills();
    s.setProgress(0.75);
    expect(fills()).not.toBe(pre);
    const text = () => s.root.querySelector('svg')!.textContent;
    expect(text()).toContain('neurons still active');
    const before = fills();
    pressed(s, 'Token', 'dog');
    expect(fills()).not.toBe(before);
  });

  it('neuron slider moves the GELU dot label', () => {
    const s = make(mlpScene());
    s.setProgress(0.6);
    const slider = s.root.querySelector<HTMLInputElement>('.scene-options input[type=range]')!;
    expect(s.root.querySelector('svg')!.textContent).toContain('neuron 0:');
    slider.value = '7';
    slider.dispatchEvent(new Event('input'));
    expect(s.root.querySelector('svg')!.textContent).toContain('neuron 7:');
  });
});

describe('residual scene', () => {
  it('shows mean and variance, ending normalized (μ≈0, σ²≈1) after the layer norm step', () => {
    const s = make(residualScene());
    s.setProgress(1);
    const text = s.root.querySelector('svg')!.textContent!;
    const stats = [...text.matchAll(/μ\s+= (-?[\d.]+)σ²\s+= (-?[\d.]+)/g)];
    expect(stats).toHaveLength(2);
    expect(Math.abs(Number(stats[1][1]))).toBeLessThan(0.002);
    expect(Number(stats[1][2])).toBeCloseTo(1, 2);
    // before panel is the raw stream: not normalized
    expect(Number(stats[0][2])).not.toBeCloseTo(1, 2);
  });

  it('before panel matches the library residual stream', () => {
    const { trace } = blockData();
    const t = trace.tokens.length - 1;
    const s = make(residualScene());
    s.setProgress(0.5);
    const text = s.root.querySelector('svg')!.textContent!;
    expect(text).toContain(`σ² = ${variance(trace.layers[0].residualAfterAttention[t]).toFixed(3)}`);
  });
});

describe('block overview', () => {
  it('clicking or pressing Enter on a component opens its chapter', () => {
    // Targets must exist in the document for navigation.
    document.body.innerHTML = '';
    for (const c of chapters) {
      const sec = document.createElement('section');
      sec.id = c.id;
      sec.innerHTML = '<h2>x</h2>';
      document.body.appendChild(sec);
    }
    const s = make(blockOverviewScene());
    document.body.appendChild(s.root);
    const links = [...s.root.querySelectorAll<SVGGElement>('[role=link]')];
    expect(links.length).toBeGreaterThanOrEqual(6);
    const byLabel = (l: string) => links.find((g) => g.getAttribute('aria-label')!.startsWith(l))!;
    byLabel('Multi-Head Attention').dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(location.hash).toBe('#multi-head');
    byLabel('MLP').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(location.hash).toBe('#mlp');
    links.find((g) => g.getAttribute('aria-label')!.startsWith('Residual add'))!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(location.hash).toBe('#residual-layernorm');
    byLabel('Single attention head').dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(location.hash).toBe('#attention');
    expect(document.activeElement?.tagName).toBe('H2');
    // every link target is a real chapter
    s.destroy();
  });

  it('highlights the active component and updates the data strip as time advances', () => {
    const s = make(blockOverviewScene());
    s.setProgress(0);
    const strip = () => s.root.querySelector('svg')!.textContent;
    expect(strip()).toContain('input x');
    s.setProgress(0.5);
    expect(strip()).toContain('after layer norm 2');
  });
});
