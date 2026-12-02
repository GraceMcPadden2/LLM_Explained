import type { SceneDefinition } from '../engine/scene';
import {
  applyTweens, arrow, divergingColor, el, heatColor, label, matrix, tweenValue, vector, type Tween,
} from '../engine/svg';
import { lerp } from '../engine/easing';
import { blockData, displayTokens, maxAbs } from './blockData';
import { choiceGroup } from './controls';

export const HEAD_COLORS = ['#58c4dd', '#ffd34d', '#83c167', '#fc6255'];

/** Multi-head attention: per-head patterns (selectable), then concat and output projection. */
export function multiHeadScene(): SceneDefinition {
  const { model, trace } = blockData();
  const nHeads = model.config.nHeads;
  const dHead = model.config.dModel / nHeads;
  const dModel = model.config.dModel;
  const T = trace.tokens.length;
  const names = displayTokens(trace);

  return {
    title: 'Multi-head attention',
    duration: 14,
    steps: [
      { time: 0, caption: `Instead of one attention pattern, the block runs ${nHeads} heads in parallel. Each head has its own query, key and value projections, so each learns its own pattern of who looks at whom. Rows are the looking token, columns the token looked at (the future is masked).` },
      { time: 3.5, caption: 'Pick a head with the selector. Heads are independent: one may favour the previous token, another spread its attention wide. The outlined row is the selected token.' },
      { time: 6, caption: `Each head uses its own weights to mix value vectors, producing a ${dHead}-number output for the selected token. These are the four colored strips.` },
      { time: 8.5, caption: `Concatenate: place the ${nHeads} head outputs side by side, giving ${dModel} numbers again, the same width as the residual stream.` },
      { time: 11, caption: `The output projection Wₒ (a ${dModel}×${dModel} matrix) mixes information across heads. Its result is what the attention sub-layer adds back into the residual stream.` },
    ],
    build(svg, ctx) {
      const state = { layer: 0, head: 0, token: T - 1 };
      let lastKey = '';

      choiceGroup(ctx.options, 'Head', Array.from({ length: nHeads }, (_, h) => ({ label: String(h + 1) })), 0, (h) => {
        state.head = h;
        ctx.requestRender();
      });
      choiceGroup(ctx.options, 'Token', names.map((n) => ({ label: n })), state.token, (i) => {
        state.token = i;
        ctx.requestRender();
      });
      choiceGroup(ctx.options, 'Layer', model.weights.layers.map((_, l) => ({ label: String(l + 1) })), 0, (l) => {
        state.layer = l;
        ctx.requestRender();
      });

      const zeroRows = Array.from({ length: T }, () => new Array<number>(T).fill(0));
      const zeroVec = new Array<number>(dHead).fill(0);

      // --- Top: patterns -------------------------------------------------
      const bigCell = Math.min(28, Math.floor(190 / T));
      const bx = 100;
      const by = 52;
      const big = el('g', {}, svg);
      const bigGrid = matrix(big, { x: bx, y: by, rows: zeroRows, cell: bigCell, colorFn: (v) => heatColor(v, 0, 1) });
      const bigTitle = label(big, { x: bx, y: 20, text: '', size: 15, color: HEAD_COLORS[0] });
      const bigRow = el('rect', { fill: 'none', stroke: '#fff', 'stroke-width': 2, rx: 3 }, big);
      names.forEach((n, i) => {
        label(big, { x: bx - 6, y: by + i * bigCell + bigCell / 2 + 4, text: n, size: 11, anchor: 'end', mono: true, color: '#9aa3b8' });
        const c = label(big, { x: bx + i * bigCell + bigCell / 2, y: by - 6, text: n, size: 11, mono: true, color: '#9aa3b8' });
        c.setAttribute('transform', `rotate(-40 ${bx + i * bigCell + bigCell / 2} ${by - 6})`);
      });

      const miniCell = 11;
      const minis = Array.from({ length: nHeads }, (_, h) => {
        const x = 360 + h * 108;
        const y = 70;
        const g = el('g', {}, svg);
        const frame = el('rect', {
          x: x - 4, y: y - 4, width: T * miniCell + 6, height: T * miniCell + 6, rx: 4, fill: 'none', 'stroke-width': 2,
        }, g);
        const grid = matrix(g, { x, y, rows: zeroRows, cell: miniCell, colorFn: (v) => heatColor(v, 0, 1) });
        const row = el('rect', {
          x, y, width: T * miniCell - 2, height: miniCell - 2, fill: 'none', stroke: '#fff', 'stroke-width': 1.5,
        }, g);
        label(g, { x: x + (T * miniCell) / 2 - 1, y: y - 12, text: `Head ${h + 1}`, size: 12, anchor: 'middle', color: HEAD_COLORS[h] });
        return { g, frame, grid, row };
      });
      label(svg, { x: 360 + (3 * 108 + T * miniCell) / 2, y: 40, text: 'all heads, same input', size: 12, anchor: 'middle', color: '#9aa3b8' });

      // --- Bottom: head outputs → concat → Wo ----------------------------
      const outScale = { value: 1 };
      const heads = Array.from({ length: nHeads }, (_, h) => {
        const v = vector(svg, {
          x: 30 + h * 156, y: 284, values: zeroVec, cell: 12, colorFn: (x) => divergingColor(x, outScale.value),
        });
        const frame = el('rect', { x: -2, y: -2, width: dHead * 12 + 2, height: 16, rx: 3, fill: 'none', stroke: HEAD_COLORS[h], 'stroke-width': 2 }, v.g);
        return { v, frame };
      });
      const lblHeads = label(svg, { x: 30, y: 276, text: `head outputs for the selected token (${dHead} numbers each)`, size: 12, color: '#9aa3b8' });
      const lblConcat = label(svg, { x: 662, y: 344, text: `concat → ${dModel}`, size: 12, color: '#ffd34d' });
      const woArrow = arrow(svg, { from: [330, 352], to: [330, 396] });
      const lblWo = label(svg, { x: 346, y: 380, text: `× Wₒ  (${dModel}×${dModel})`, size: 13, color: '#ffd34d' });
      const outScale2 = { value: 1 };
      const out = vector(svg, { x: 30, y: 404, values: new Array<number>(dModel).fill(0), cell: 12, colorFn: (x) => divergingColor(x, outScale2.value) });
      const lblOut = label(svg, { x: 662, y: 416, text: 'attention output', size: 12, color: '#83c167' });
      const legend = label(svg, { x: 30, y: 442, text: 'red = negative, blue = positive', size: 11, color: '#9aa3b8' });

      const refresh = () => {
        const lt = trace.layers[state.layer];
        const t = state.token;
        const h = state.head;
        bigGrid.setValues(lt.attentionWeights[h]);
        bigTitle.textContent = `Head ${h + 1} · layer ${state.layer + 1}`;
        bigTitle.setAttribute('fill', HEAD_COLORS[h]);
        bigRow.setAttribute('x', String(bx));
        bigRow.setAttribute('y', String(by + t * bigCell));
        bigRow.setAttribute('width', String(T * bigCell - 2));
        bigRow.setAttribute('height', String(bigCell - 2));
        minis.forEach((m, i) => {
          m.grid.setValues(lt.attentionWeights[i]);
          m.frame.setAttribute('stroke', i === h ? HEAD_COLORS[i] : '#2a3142');
          m.row.setAttribute('y', String(70 + t * miniCell));
        });
        outScale.value = maxAbs(...lt.headOutputs.map((ho) => ho[t])) || 1;
        outScale2.value = maxAbs(lt.attentionOutput[t]) || 1;
        heads.forEach((hd, i) => {
          hd.v.setValues([lt.headOutputs[i][t]]);
          hd.frame.setAttribute('stroke-width', i === h ? '3' : '1.5');
        });
        out.setValues([lt.attentionOutput[t]]);
      };

      const tweens: Tween[] = [];
      const fade = (start: number, dur: number, set: (o: number) => void) => tweens.push(tweenValue(start, dur, 0, 1, set));
      fade(0, 1.2, (o) => big.setAttribute('opacity', String(o)));
      minis.forEach((m, i) => fade(0.4 + i * 0.3, 0.8, (o) => m.g.setAttribute('opacity', String(o))));
      fade(3.5, 0.6, (o) => bigRow.setAttribute('opacity', String(o)));
      heads.forEach((hd, i) => {
        fade(6 + i * 0.25, 0.7, (o) => hd.v.setOpacity(o));
        // Slide together into one concatenated row.
        tweens.push(tweenValue(8.5, 1.5, 0, 1, (p) => hd.v.moveTo(lerp(30 + i * 156, 30 + i * 144, p), lerp(284, 336, p))));
      });
      fade(9.5, 0.6, (o) => lblConcat.setAttribute('opacity', String(o)));
      tweens.push(tweenValue(11, 1.2, 0, 1, (p) => woArrow.setProgress(p)));
      fade(11, 0.8, (o) => lblWo.setAttribute('opacity', String(o)));
      fade(12, 1.2, (o) => { out.setOpacity(o); lblOut.setAttribute('opacity', String(o)); });
      fade(6, 0.6, (o) => legend.setAttribute('opacity', String(o)));

      return (time) => {
        const key = `${state.layer}:${state.head}:${state.token}`;
        if (key !== lastKey) {
          lastKey = key;
          refresh();
        }
        applyTweens(tweens, time);
        // Strip label: visible while the strips are separate (6→8.5), fading out as they merge.
        lblHeads.setAttribute('opacity', String(time < 6 ? 0 : Math.max(0, Math.min(1, (time - 6) / 0.6, 1 - (time - 8.5) / 1))));
      };
    },
  };
}
