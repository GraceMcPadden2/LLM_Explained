import type { SceneDefinition } from '../engine/scene';
import { applyTweens, divergingColor, el, label, tweenValue, vector, type Tween } from '../engine/svg';
import { lerp } from '../engine/easing';
import { blockData, displayTokens, histogram, maxAbs, mean, normalize, variance } from './blockData';
import { choiceGroup } from './controls';

const BINS = 21;

/** Residual stream: animated adds, plus layer norm as before/after distributions with mean and variance. */
export function residualScene(): SceneDefinition {
  const { model, trace } = blockData();
  const { dModel } = model.config;
  const T = trace.tokens.length;
  const names = displayTokens(trace);

  return {
    title: 'Residual stream and layer norm',
    duration: 16,
    steps: [
      { time: 0, caption: `The residual stream is the token's ${dModel}-number vector as it travels through the block. Every sub-layer reads from it and writes back into it; nothing overwrites it.` },
      { time: 2.5, caption: 'Residual add 1: the attention output is added, number by number, to the stream. The skip connection means the original information always survives, and gradients can flow straight through.' },
      { time: 6, caption: 'Layer norm: before a sub-layer reads the stream, the values are rescaled. Left is the distribution of the stream\'s numbers, with its mean μ and variance σ² computed from them.' },
      { time: 9, caption: 'Subtract the mean and divide by √(σ² + ε): the distribution slides to center 0 and rescales to variance 1. (The learnable gain γ and bias β start at 1 and 0, so they change nothing yet.)' },
      { time: 12.5, caption: 'Residual add 2: the MLP output is added in the same way. The result is the stream that enters the next layer.' },
    ],
    build(svg, ctx) {
      const state = { layer: 0, token: T - 1 };
      let lastKey = '';
      choiceGroup(ctx.options, 'Token', names.map((n) => ({ label: n })), state.token, (i) => {
        state.token = i;
        ctx.requestRender();
      });
      choiceGroup(ctx.options, 'Layer', model.weights.layers.map((_, l) => ({ label: String(l + 1) })), 0, (l) => {
        state.layer = l;
        ctx.requestRender();
      });

      const zeros = new Array<number>(dModel).fill(0);
      const scale = { v: 1 };
      const color = (v: number) => divergingColor(v, scale.v);
      const rowDefs: { text: string; y: number; col: string }[] = [
        { text: 'x  (stream in)', y: 14, col: '#e8ebf2' },
        { text: 'attention output', y: 40, col: '#83c167' },
        { text: "x′ = x + attention", y: 66, col: '#ffd34d' },
        { text: 'MLP output', y: 92, col: '#83c167' },
        { text: 'x″ = x′ + MLP', y: 118, col: '#ffd34d' },
      ];
      const X0 = 170;
      const rowsG = rowDefs.map((r) => {
        const g = el('g', {}, svg);
        label(g, { x: X0 - 10, y: r.y + 10, text: r.text, size: 12, anchor: 'end', color: r.col });
        const v = vector(g, { x: X0, y: r.y, values: zeros, cell: 10, colorFn: color });
        return { g, v };
      });
      const plus1 = label(svg, { x: X0 - 150, y: 56, text: '+', size: 20, color: '#ffd34d' });
      const plus2 = label(svg, { x: X0 - 150, y: 108, text: '+', size: 20, color: '#ffd34d' });

      // --- histograms ----------------------------------------------------
      const panel = { w: 310, h: 130, y: 205 };
      const lefts = [40, 450];
      const histG = el('g', {}, svg);
      const mkPanel = (x0: number, title: string, col: string) => {
        label(histG, { x: x0, y: panel.y - 14, text: title, size: 14, color: col });
        el('rect', { x: x0, y: panel.y, width: panel.w, height: panel.h, fill: '#0b0d12', stroke: '#2a3142', rx: 4 }, histG);
        const bw = panel.w / BINS;
        const bars = Array.from({ length: BINS }, (_, i) =>
          el('rect', { x: x0 + i * bw + 1, width: bw - 2, fill: col, opacity: 0.85, y: panel.y + panel.h, height: 0 }, histG));
        const meanLine = el('line', { y1: panel.y, y2: panel.y + panel.h, stroke: '#fff', 'stroke-width': 2 }, histG);
        const band = el('rect', { y: panel.y, height: 6, fill: '#fff', opacity: 0.5 }, histG);
        const zeroTick = el('line', { x1: x0 + panel.w / 2, x2: x0 + panel.w / 2, y1: panel.y + panel.h, y2: panel.y + panel.h + 6, stroke: '#9aa3b8' }, histG);
        label(histG, { x: x0 + panel.w / 2, y: panel.y + panel.h + 18, text: '0', size: 11, anchor: 'middle', color: '#9aa3b8' });
        const stat1 = label(histG, { x: x0, y: panel.y + panel.h + 36, text: '', size: 13, mono: true, color: '#e8ebf2' });
        const stat2 = label(histG, { x: x0, y: panel.y + panel.h + 54, text: '', size: 13, mono: true, color: '#e8ebf2' });
        void zeroTick;
        return { x0, bars, meanLine, band, stat1, stat2 };
      };
      const before = mkPanel(lefts[0], 'before: x′ (raw stream)', '#ffd34d');
      const after = mkPanel(lefts[1], 'after: layer norm(x′)', '#58c4dd');
      label(histG, { x: 400, y: panel.y + panel.h / 2 + 4, text: '→', size: 22, anchor: 'middle', color: '#ffd34d' });
      label(histG, { x: 400, y: panel.y + panel.h / 2 + 22, text: '(x−μ)/√(σ²+ε)', size: 9, anchor: 'middle', color: '#9aa3b8' });
      label(histG, { x: 40, y: 438, text: 'Histograms count the 48 numbers of the selected token\'s vector. Both share one horizontal scale.', size: 11, color: '#9aa3b8' });

      let xPrime: number[] = [];
      let xHat: number[] = [];
      let range = 1;
      let mix = 0;
      let lastDraw = '';

      const drawPanel = (p: ReturnType<typeof mkPanel>, values: number[]) => {
        const counts = histogram(values, BINS, range);
        const top = Math.max(...counts, 1);
        counts.forEach((c, i) => {
          const h = (c / top) * (panel.h - 12);
          p.bars[i].setAttribute('height', String(h));
          p.bars[i].setAttribute('y', String(panel.y + panel.h - h));
        });
        const m = mean(values);
        const v = variance(values);
        const sd = Math.sqrt(v);
        const px = (val: number) => p.x0 + ((val + range) / (2 * range)) * panel.w;
        const clampX = (x: number) => Math.max(p.x0, Math.min(p.x0 + panel.w, x));
        p.meanLine.setAttribute('x1', String(clampX(px(m))));
        p.meanLine.setAttribute('x2', String(clampX(px(m))));
        const bx0 = clampX(px(m - sd));
        p.band.setAttribute('x', String(bx0));
        p.band.setAttribute('width', String(Math.max(0, clampX(px(m + sd)) - bx0)));
        p.stat1.textContent = `μ  = ${m.toFixed(3)}`;
        p.stat2.textContent = `σ² = ${v.toFixed(3)}`;
      };

      const refresh = () => {
        const lt = trace.layers[state.layer];
        const t = state.token;
        xPrime = lt.residualAfterAttention[t];
        xHat = normalize(xPrime);
        range = Math.ceil(Math.max(maxAbs(xPrime), maxAbs(xHat), 1) * 1.05);
        scale.v = maxAbs(lt.input[t], lt.attentionOutput[t], xPrime, lt.mlpOutput[t], lt.output[t]) || 1;
        const rows = [lt.input[t], lt.attentionOutput[t], xPrime, lt.mlpOutput[t], lt.output[t]];
        rowsG.forEach((r, i) => r.v.setValues([rows[i]]));
        lastDraw = '';
      };

      const tweens: Tween[] = [];
      const fade = (start: number, dur: number, set: (o: number) => void) => tweens.push(tweenValue(start, dur, 0, 1, set));
      const slide = (start: number, i: number, fromY: number, toY: number) =>
        tweens.push(tweenValue(start, 1.2, 0, 1, (p) => rowsG[i].g.setAttribute('transform', `translate(0 ${lerp(fromY, toY, p) - rowDefs[i].y})`)));
      fade(0, 0.8, (o) => rowsG[0].g.setAttribute('opacity', String(o)));
      // Add 1: attention output drops in from the side, then the sum appears.
      slide(2.5, 1, 14, 40);
      fade(2.5, 0.8, (o) => rowsG[1].g.setAttribute('opacity', String(o)));
      fade(3.5, 0.5, (o) => plus1.setAttribute('opacity', String(o)));
      fade(4, 1.5, (o) => rowsG[2].g.setAttribute('opacity', String(o)));
      fade(6, 1, (o) => histG.setAttribute('opacity', String(o)));
      // Add 2
      slide(12.5, 3, 66, 92);
      fade(12.5, 0.8, (o) => rowsG[3].g.setAttribute('opacity', String(o)));
      fade(13.5, 0.5, (o) => plus2.setAttribute('opacity', String(o)));
      fade(14, 1.5, (o) => rowsG[4].g.setAttribute('opacity', String(o)));
      const morph: Tween = { start: 9, duration: 3, apply: (p) => (mix = p) };

      return (time) => {
        const key = `${state.layer}:${state.token}`;
        if (key !== lastKey) {
          lastKey = key;
          refresh();
        }
        applyTweens([morph], time);
        applyTweens(tweens, time);
        const drawKey = `${key}:${mix.toFixed(3)}`;
        if (drawKey !== lastDraw) {
          lastDraw = drawKey;
          drawPanel(before, xPrime);
          // Live statistics of the values as they slide from raw to normalized.
          drawPanel(after, xPrime.map((v, i) => lerp(v, xHat[i], mix)));
        }
      };
    },
  };
}
