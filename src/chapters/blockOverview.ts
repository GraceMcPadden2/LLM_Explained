import type { SceneDefinition } from '../engine/scene';
import { applyTweens, divergingColor, el, label, tweenValue, vector, type Tween } from '../engine/svg';
import { lerp } from '../engine/easing';
import { blockData, displayTokens, maxAbs } from './blockData';
import { choiceGroup } from './controls';
import { openChapter } from './nav';

interface Part {
  key: string;
  name: string;
  sub: string;
  w: number;
  /** Chapter opened when clicked (none for plain input/output markers). */
  target?: string;
  shape?: 'circle';
}

/** The whole block at a glance. Clicking a component opens its detailed chapter. */
export function blockOverviewScene(): SceneDefinition {
  const { model, trace } = blockData();
  const T = trace.tokens.length;
  const names = displayTokens(trace);

  const parts: Part[] = [
    { key: 'input', name: 'Input', sub: 'x', w: 64 },
    { key: 'ln1', name: 'Layer Norm', sub: 'normalize', w: 96, target: 'residual-layernorm' },
    { key: 'mha', name: 'Multi-Head Attention', sub: 'tokens look at each other', w: 150, target: 'multi-head' },
    { key: 'add1', name: '+', sub: 'residual add', w: 40, target: 'residual-layernorm', shape: 'circle' },
    { key: 'ln2', name: 'Layer Norm', sub: 'normalize', w: 96, target: 'residual-layernorm' },
    { key: 'mlp', name: 'MLP', sub: 'per-token network', w: 120, target: 'mlp' },
    { key: 'add2', name: '+', sub: 'residual add', w: 40, target: 'residual-layernorm', shape: 'circle' },
    { key: 'out', name: 'Output', sub: 'to next layer', w: 72 },
  ];
  const gap = 24;
  const W = 860;
  const total = parts.reduce((s, p) => s + p.w, 0) + gap * (parts.length - 1);
  let cursor = (W - total) / 2;
  const geo = parts.map((p) => {
    const x = cursor;
    cursor += p.w + gap;
    return { ...p, x, cx: x + p.w / 2 };
  });
  const cy = 190;

  return {
    title: 'Transformer block overview',
    width: W,
    height: 400,
    duration: 16,
    steps: [
      { time: 0, caption: `A transformer block takes each token's ${model.config.dModel}-number vector and refines it. The whole model stacks ${model.config.nLayers} (real ones, dozens of) identical blocks. Click any component to open its detailed view.` },
      { time: 2, caption: 'Layer norm rescales the vector so the next step sees well-behaved numbers.' },
      { time: 4, caption: 'Multi-head attention lets the token gather information from earlier tokens. It is the only place tokens talk to each other.' },
      { time: 6, caption: 'Residual add: the attention result is added to the vector that skipped around it (the arc above). The stream keeps what it had and gains something new.' },
      { time: 8, caption: 'A second layer norm prepares the stream for the MLP.' },
      { time: 10, caption: 'The MLP expands each token\'s vector 4×, applies GELU, and projects back down, processing every token separately.' },
      { time: 12, caption: 'A second residual add writes the MLP result into the stream.' },
      { time: 14, caption: 'The output has the same shape as the input, so it can feed the next block, which repeats the whole pattern. The strip below shows the actual numbers at each stage.' },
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

      // Skip connections first so boxes draw on top.
      const skipTop = 96;
      const skip = (fromIdx: number, toIdx: number, text: string) => {
        const x0 = geo[fromIdx].x + geo[fromIdx].w + gap / 2;
        const x1 = geo[toIdx].cx;
        el('path', {
          d: `M${x0},${cy} L${x0},${skipTop + 10} Q${x0},${skipTop} ${x0 + 10},${skipTop} L${x1 - 10},${skipTop} Q${x1},${skipTop} ${x1},${skipTop + 10} L${x1},${cy - 24}`,
          fill: 'none', stroke: '#83c167', 'stroke-width': 2.5, 'stroke-dasharray': '6 5',
        }, svg);
        el('path', { d: `M${x1 - 5},${cy - 32} L${x1},${cy - 22} L${x1 + 5},${cy - 32}`, fill: 'none', stroke: '#83c167', 'stroke-width': 2.5 }, svg);
        label(svg, { x: (x0 + x1) / 2, y: skipTop - 8, text, size: 12, anchor: 'middle', color: '#83c167' });
      };
      skip(0, 3, 'skip connection (residual)');
      skip(3, 6, 'skip connection (residual)');
      el('line', { x1: geo[0].x + geo[0].w, y1: cy, x2: geo[7].x, y2: cy, stroke: '#2a3142', 'stroke-width': 2, 'stroke-linecap': 'round' }, svg);

      const shapes = geo.map((p) => {
        const g = el('g', {}, svg);
        const h = p.shape ? 40 : 76;
        const shape = p.shape
          ? el('circle', { cx: p.cx, cy, r: 20, fill: '#151922', stroke: '#9aa3b8', 'stroke-width': 2.5 }, g)
          : el('rect', { x: p.x, y: cy - h / 2, width: p.w, height: h, rx: 8, fill: '#151922', stroke: p.target ? '#58c4dd' : '#9aa3b8', 'stroke-width': 2.5 }, g);
        if (p.shape) label(g, { x: p.cx, y: cy + 7, text: '+', size: 22, anchor: 'middle', color: '#ffd34d' });
        else {
          const words = p.name.split(' ');
          const lines = p.key === 'mha' ? ['Multi-Head', 'Attention'] : words.length > 1 ? [words[0], words.slice(1).join(' ')] : [p.name];
          lines.forEach((ln, i) => label(g, { x: p.cx, y: cy - 4 + (i - (lines.length - 1) / 2) * 17, text: ln, size: 14, anchor: 'middle', color: '#e8ebf2' }));
        }
        label(svg, { x: p.cx, y: cy + 62, text: p.sub, size: 11, anchor: 'middle', color: '#9aa3b8' });
        if (p.target) {
          g.setAttribute('class', 'diagram-link');
          g.setAttribute('role', 'link');
          g.setAttribute('tabindex', '0');
          g.setAttribute('aria-label', `${p.name === '+' ? 'Residual add' : p.name}: open detailed view`);
          const go = () => openChapter(p.target!);
          g.addEventListener('click', go);
          g.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              e.stopPropagation();
              go();
            }
          });
          label(svg, { x: p.cx, y: cy + 78, text: 'click to open', size: 10, anchor: 'middle', color: '#58c4dd' });
        }
        return shape;
      });

      // The single-head view lives inside the attention component.
      const sub = el('g', { class: 'diagram-link', role: 'link', tabindex: 0, 'aria-label': 'Single attention head: open detailed view' }, svg);
      label(sub, { x: geo[2].cx, y: cy + 96, text: 'how one head works →', size: 11, anchor: 'middle', color: '#ffd34d' });
      sub.addEventListener('click', () => openChapter('attention'));
      sub.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          e.stopPropagation();
          openChapter('attention');
        }
      });

      // --- Data strip ----------------------------------------------------
      const stageTitles = ['input x', 'after layer norm 1', 'attention output', "x′ = x + attention", 'after layer norm 2', 'MLP output', 'block output x″'];
      const stageForPart = [0, 1, 2, 3, 4, 5, 6, 6];
      const scale = { v: 1 };
      const strip = vector(svg, { x: (W - model.config.dModel * 10) / 2, y: 338, values: new Array<number>(model.config.dModel).fill(0), cell: 10, colorFn: (v) => divergingColor(v, scale.v) });
      const stripLbl = label(svg, { x: W / 2, y: 330, text: '', size: 12, anchor: 'middle', color: '#ffd34d' });
      const dot = el('circle', { r: 7, cy: cy - 52, fill: '#ffd34d', stroke: '#000', 'stroke-width': 1.5, cx: geo[0].cx }, svg);

      const stepTimes = [0, 2, 4, 6, 8, 10, 12, 14];
      let stages: number[][] = [];
      let lastActive = -2;
      const refresh = () => {
        const lt = trace.layers[state.layer];
        const t = state.token;
        stages = [lt.input[t], lt.ln1[t], lt.attentionOutput[t], lt.residualAfterAttention[t], lt.ln2[t], lt.mlpOutput[t], lt.output[t]];
        scale.v = maxAbs(...stages) || 1;
        lastActive = -2;
      };

      const tweens: Tween[] = [tweenValue(0, 0.8, 0, 1, (o) => strip.setOpacity(o))];
      return (time) => {
        const key = `${state.layer}:${state.token}`;
        if (key !== lastKey) {
          lastKey = key;
          refresh();
        }
        applyTweens(tweens, time);
        let active = 0;
        stepTimes.forEach((st, i) => { if (st <= time + 1e-9) active = i; });
        if (active !== lastActive) {
          lastActive = active;
          shapes.forEach((s, i) => s.setAttribute('stroke', i === active ? '#ffd34d' : geo[i].target ? '#58c4dd' : '#9aa3b8'));
          shapes.forEach((s, i) => s.setAttribute('stroke-width', i === active ? '4' : '2.5'));
          strip.setValues([stages[stageForPart[active]]]);
          stripLbl.textContent = stageTitles[stageForPart[active]];
        }
        // The dot glides to the next component during the 0.8s before each step begins.
        const next = stepTimes.findIndex((st) => st > time + 1e-9);
        let cx = geo[active].cx;
        if (next > 0) {
          const p = Math.max(0, 1 - (stepTimes[next] - time) / 0.8);
          cx = lerp(geo[next - 1].cx, geo[next].cx, p);
        }
        dot.setAttribute('cx', String(cx));
      };
    },
  };
}
