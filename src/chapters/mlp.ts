import type { SceneDefinition } from '../engine/scene';
import { applyTweens, arrow, divergingColor, el, label, matrix, tweenValue, vector, type Tween } from '../engine/svg';
import { lerp } from '../engine/easing';
import { gelu } from '../transformer';
import { blockData, displayTokens, maxAbs } from './blockData';
import { choiceGroup, sliderControl } from './controls';

/** MLP: expand to 4×, GELU, project back, with a per-neuron heatmap for the selected token. */
export function mlpScene(): SceneDefinition {
  const { model, trace } = blockData();
  const { dModel, dFF } = model.config;
  const T = trace.tokens.length;
  const names = displayTokens(trace);
  const cols = 24;
  const rows = Math.ceil(dFF / cols);

  return {
    title: 'MLP (feed-forward network)',
    duration: 12,
    steps: [
      { time: 0, caption: `The MLP works on one token at a time. Its input is that token's ${dModel}-number vector (after layer norm). Use the selectors to choose the token and layer.` },
      { time: 2.5, caption: `Expansion: a ${dModel}×${dFF} matrix W₁ turns ${dModel} numbers into ${dFF}, which is ${dFF / dModel}× wider. Each of the ${dFF} cells is one neuron's pre-activation; blue is positive, red negative.` },
      { time: 5.5, caption: 'GELU is a smooth gate: large positive values pass through almost unchanged, negative values are squashed toward zero. Watch the neuron heatmap go dark as most neurons switch off. The dot rides the GELU curve for the neuron picked with the slider.' },
      { time: 8.5, caption: `Projection: W₂ (${dFF}×${dModel}) squeezes the surviving activations back down to ${dModel} numbers. This vector is added to the residual stream.` },
    ],
    build(svg, ctx) {
      const state = { layer: 0, token: T - 1, neuron: 0 };
      let lastKey = '';
      let lastData = '';

      choiceGroup(ctx.options, 'Token', names.map((n) => ({ label: n })), state.token, (i) => {
        state.token = i;
        ctx.requestRender();
      });
      choiceGroup(ctx.options, 'Layer', model.weights.layers.map((_, l) => ({ label: String(l + 1) })), 0, (l) => {
        state.layer = l;
        ctx.requestRender();
      });
      sliderControl(ctx.options, 'Neuron', 0, dFF - 1, 0, (n) => {
        state.neuron = n;
        ctx.requestRender();
      });

      const zeros = (n: number) => new Array<number>(n).fill(0);
      const scales = { inp: 1, hid: 1, out: 1 };

      label(svg, { x: 30, y: 22, text: `input: layer-normed token (${dModel})`, size: 12, color: '#9aa3b8' });
      const input = vector(svg, { x: 30, y: 30, values: zeros(dModel), cell: 10, colorFn: (v) => divergingColor(v, scales.inp) });

      const a1 = arrow(svg, { from: [270, 50], to: [270, 92] });
      const lblW1 = label(svg, { x: 284, y: 76, text: `× W₁  → ${dFF / dModel}× wider`, size: 13, color: '#ffd34d' });

      const lblHid = label(svg, { x: 30, y: 100, text: '', size: 12, color: '#9aa3b8' });
      const gridG = el('g', {}, svg);
      const hidden = matrix(gridG, {
        x: 30, y: 108,
        rows: Array.from({ length: rows }, () => zeros(cols)),
        cell: 20, colorFn: (v) => divergingColor(v, scales.hid),
      });
      const sel = el('rect', { width: 18, height: 18, rx: 3, fill: 'none', stroke: '#fff', 'stroke-width': 2.5 }, gridG);
      const lblCount = label(svg, { x: 30, y: 292, text: '', size: 12, color: '#ffd34d' });

      const a2 = arrow(svg, { from: [270, 300], to: [270, 342] });
      const lblW2 = label(svg, { x: 284, y: 326, text: `× W₂  → back to ${dModel}`, size: 13, color: '#ffd34d' });
      const lblOut = label(svg, { x: 30, y: 358, text: `MLP output (${dModel}) → added to the residual stream`, size: 12, color: '#83c167' });
      const out = vector(svg, { x: 30, y: 366, values: zeros(dModel), cell: 10, colorFn: (v) => divergingColor(v, scales.out) });

      // --- GELU curve panel ---------------------------------------------
      const px = 560, py = 130, pw = 210, ph = 160, R = 3;
      const X = (v: number) => px + ((v + R) / (2 * R)) * pw;
      const Y = (v: number) => py + ph - ((v + 0.5) / (R + 0.5)) * ph;
      const curve = el('g', {}, svg);
      el('rect', { x: px, y: py, width: pw, height: ph, fill: '#0b0d12', stroke: '#2a3142', rx: 4 }, curve);
      el('line', { x1: X(-R), y1: Y(0), x2: X(R), y2: Y(0), stroke: '#2a3142' }, curve);
      el('line', { x1: X(0), y1: Y(-0.5), x2: X(0), y2: Y(R), stroke: '#2a3142' }, curve);
      el('line', { x1: X(-R), y1: Y(-R), x2: X(R), y2: Y(R), stroke: '#9aa3b8', 'stroke-dasharray': '4 4', opacity: 0.6 }, curve);
      const pts: string[] = [];
      for (let i = 0; i <= 60; i++) {
        const x = -R + (2 * R * i) / 60;
        pts.push(`${i === 0 ? 'M' : 'L'}${X(x).toFixed(1)},${Y(gelu(x)).toFixed(1)}`);
      }
      el('path', { d: pts.join(' '), fill: 'none', stroke: '#58c4dd', 'stroke-width': 3 }, curve);
      label(curve, { x: px + pw / 2, y: py - 10, text: 'GELU(x)', size: 14, anchor: 'middle', color: '#58c4dd' });
      label(curve, { x: px + pw - 4, y: py + ph + 16, text: 'x (pre-activation)', size: 11, anchor: 'end', color: '#9aa3b8' });
      label(curve, { x: X(R) - 4, y: Y(R) + 14, text: 'y = x', size: 11, anchor: 'end', color: '#9aa3b8' });
      const dot = el('circle', { r: 6, fill: '#ffd34d', stroke: '#000', 'stroke-width': 1.5 }, curve);
      const dotLbl = label(curve, { x: px + 6, y: py + ph + 34, text: '', size: 12, color: '#ffd34d', mono: true });

      let pre: number[] = [];
      let post: number[] = [];
      let mix = 0;

      const paint = () => {
        const vals = pre.map((v, i) => lerp(v, post[i], mix));
        const grid = Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => vals[r * cols + c] ?? 0));
        hidden.setValues(grid);
        const n = state.neuron;
        sel.setAttribute('x', String(30 + (n % cols) * 20));
        sel.setAttribute('y', String(108 + Math.floor(n / cols) * 20));
        const x = Math.max(-R, Math.min(R, pre[n]));
        const y = lerp(x, gelu(pre[n]), mix);
        dot.setAttribute('cx', String(X(x)));
        dot.setAttribute('cy', String(Y(Math.max(-0.5, Math.min(R, y)))));
        dotLbl.textContent = `neuron ${n}: ${pre[n].toFixed(2)} → ${gelu(pre[n]).toFixed(2)}`;
        const active = post.filter((v) => v > 0.1 * scales.hid).length;
        lblCount.textContent = mix > 0.5 ? `${active} of ${dFF} neurons still active after GELU (> 10% of the peak)` : '';
      };

      const refresh = () => {
        const lt = trace.layers[state.layer];
        const t = state.token;
        pre = lt.mlpPreActivation[t];
        post = lt.mlpActivation[t];
        scales.inp = maxAbs(lt.ln2[t]) || 1;
        scales.hid = maxAbs(pre) || 1;
        scales.out = maxAbs(lt.mlpOutput[t]) || 1;
        input.setValues([lt.ln2[t]]);
        out.setValues([lt.mlpOutput[t]]);
        lblHid.textContent = mix > 0.5 ? `after GELU (${dFF} neurons)` : `pre-activation (${dFF} neurons) = ${rows} rows × ${cols}`;
      };

      const tweens: Tween[] = [];
      const fade = (start: number, dur: number, set: (o: number) => void) => tweens.push(tweenValue(start, dur, 0, 1, set));
      fade(0, 1, (o) => input.setOpacity(o));
      tweens.push(tweenValue(2.5, 1, 0, 1, (p) => a1.setProgress(p)));
      fade(2.5, 0.8, (o) => lblW1.setAttribute('opacity', String(o)));
      fade(3, 1.5, (o) => { gridG.setAttribute('opacity', String(o)); lblHid.setAttribute('opacity', String(o)); });
      fade(5.5, 0.6, (o) => curve.setAttribute('opacity', String(o)));
      tweens.push(tweenValue(8.5, 1, 0, 1, (p) => a2.setProgress(p)));
      fade(8.5, 0.8, (o) => lblW2.setAttribute('opacity', String(o)));
      fade(9.5, 1.2, (o) => { out.setOpacity(o); lblOut.setAttribute('opacity', String(o)); });
      const morph: Tween = { start: 5.5, duration: 2.5, apply: (p) => (mix = p) };

      return (time) => {
        applyTweens([morph], time);
        const key = `${state.layer}:${state.token}`;
        if (key !== lastKey) {
          lastKey = key;
          refresh();
        }
        applyTweens(tweens, time);
        // Repaint only when something visible changed.
        const dataKey = `${key}:${state.neuron}:${mix.toFixed(3)}`;
        if (dataKey !== lastData) {
          lastData = dataKey;
          lblHid.textContent = mix > 0.5 ? `after GELU (${dFF} neurons)` : `pre-activation (${dFF} neurons) = ${rows} rows × ${cols}`;
          paint();
        }
      };
    },
  };
}
