import type { Session } from '../session';
import { MAX_VISIBLE_TOKENS } from '../session';
import { sinusoidalPositions } from '../transformer';
import { applyTweens, divergingColor, el, matrix, token, tweenValue, type Tween } from '../engine/svg';
import type { SceneDefinition } from '../engine/scene';
import { EMBED_SCALE } from './embeddings';
import { COLORS, MONO, bindSelect, clipRect, fadeIn, liveScene, opacityOf, selectFrame, setFrame, shorten } from './shared';

/** Positions drawn in the PE table heatmap. */
const TABLE_POSITIONS = 32;
const TABLE_X = 24;
const TABLE_Y = 54;
const TABLE_CELL_W = 7;
const TABLE_CELL_H = 9;
const MAT_X = 494;
const MAT_CELL_W = 6;
const ROW_H = 10;
const BLOCK_Y = [44, 184, 324];

export function positionalScene(session: Session): SceneDefinition {
  return liveScene(session, {
    title: 'Positional encoding',
    duration: 11,
    steps: [
      {
        time: 0,
        caption:
          'Self-attention is permutation-invariant: shuffle the input tokens and every token still sees the same set of vectors. Word order has to be injected into the vectors themselves. The heatmap is a table of fixed sinusoidal encodings: one row per position, one column per dimension.',
      },
      {
        time: 3,
        caption:
          'PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(same angle). Each dimension pair is a sinusoid with its own wavelength, from 2π up to 10000·2π. The left columns flip quickly (fine position), the right ones slowly (coarse position), like digits of a counter in different bases. Shifting by k positions is a linear map of the encoding, which makes relative offsets easy to learn.',
      },
      {
        time: 5,
        caption:
          'Take the rows for your tokens’ positions 0…n−1 and line them up with the token embeddings. Both are n × d, so they can simply be added: no concatenation, so d_model stays fixed. Nothing here is trained; the table is computed. (Many modern models use learned or rotary positions instead.)',
      },
      {
        time: 8,
        caption:
          'x₀ = E[id] + PE[pos], element-wise. This matrix is exactly what the first transformer layer receives. The same token at two positions now gives two different vectors (try “the … the”), so attention can tell them apart. Click a token to compare the three vectors numerically.',
      },
    ],
    buildFor(svg, state, api) {
      const { trace } = state;
      const n = Math.min(trace.tokens.length, MAX_VISIBLE_TOKENS);
      const d = trace.tokenEmbeddings[0].length;
      const tweens: Tween[] = [];
      const matW = d * MAT_CELL_W;

      // Sinusoidal table from the inference library (the trace only holds n rows).
      const table = sinusoidalPositions(Math.max(TABLE_POSITIONS, n), d).slice(0, TABLE_POSITIONS);
      const tableW = d * TABLE_CELL_W;
      const tableH = TABLE_POSITIONS * TABLE_CELL_H;

      const title = el('text', { x: TABLE_X, y: 40, fill: COLORS.text, 'font-size': 14 }, svg);
      title.textContent = 'PE table · positions 0–31 × dimensions';
      const clip = clipRect(svg, 0, 0, tableW, tableH);
      const heat = matrix(svg, {
        x: TABLE_X, y: TABLE_Y, rows: table, cellW: TABLE_CELL_W, cellH: TABLE_CELL_H, gap: 1, color: (v) => divergingColor(v, 1),
      });
      heat.g.setAttribute('clip-path', `url(#${clip.id})`);
      tweens.push(fadeIn(0, 0.5, opacityOf(title)));
      tweens.push(tweenValue(0.3, 2.4, 0, 1, (v) => clip.rect.setAttribute('width', String(tableW * v))));

      const axisX = el('text', { x: TABLE_X + tableW / 2, y: TABLE_Y + tableH + 18, 'text-anchor': 'middle', fill: COLORS.muted, 'font-size': 12 }, svg);
      axisX.textContent = 'dimension →   (fast oscillation on the left, slow on the right)';
      const axisY = el('text', {
        transform: `translate(${TABLE_X - 8} ${TABLE_Y + tableH / 2}) rotate(-90)`, 'text-anchor': 'middle', fill: COLORS.muted, 'font-size': 12,
      }, svg);
      axisY.textContent = 'position ↓';
      tweens.push(fadeIn(2.4, 0.8, opacityOf(axisX)));
      tweens.push(fadeIn(2.4, 0.8, opacityOf(axisY)));

      const formula = el('text', { x: TABLE_X, y: TABLE_Y + tableH + 46, fill: COLORS.yellow, 'font-size': 13, 'font-family': MONO }, svg);
      formula.textContent = 'PE(pos,2i)   = sin(pos / 10000^(2i/d))';
      const formula2 = el('text', { x: TABLE_X, y: TABLE_Y + tableH + 66, fill: COLORS.yellow, 'font-size': 13, 'font-family': MONO }, svg);
      formula2.textContent = 'PE(pos,2i+1) = cos(pos / 10000^(2i/d))';
      tweens.push(fadeIn(3, 0.8, opacityOf(formula)));
      tweens.push(fadeIn(3.3, 0.8, opacityOf(formula2)));

      // Outline of the rows used for this sentence.
      const used = el('rect', {
        x: TABLE_X - 2, y: TABLE_Y - 2, width: tableW + 2, height: n * TABLE_CELL_H + 2, rx: 3, fill: 'none', stroke: COLORS.yellow, 'stroke-width': 2,
      }, svg);
      tweens.push(fadeIn(5, 0.8, opacityOf(used)));

      // Right-hand stack: E, PE rows, and their sum (all from the trace).
      const blocks: { y: number; label: string; rows: number[][]; scale: number; at: number }[] = [
        { y: BLOCK_Y[0], label: 'token embeddings E[id]', rows: trace.tokenEmbeddings.slice(0, n), scale: EMBED_SCALE, at: 5 },
        { y: BLOCK_Y[1], label: '+ positional encodings PE[pos]', rows: trace.positionalEncodings.slice(0, n), scale: 1, at: 6 },
        { y: BLOCK_Y[2], label: '= input to layer 1', rows: trace.embeddings.slice(0, n), scale: EMBED_SCALE, at: 8 },
      ];
      blocks.forEach((b, bi) => {
        const lab = el('text', { x: MAT_X, y: b.y - 8, fill: COLORS.text, 'font-size': 13 }, svg);
        lab.textContent = `${b.label}  (n × d)`;
        const m = matrix(svg, {
          x: MAT_X, y: b.y, rows: b.rows, cellW: MAT_CELL_W, cellH: ROW_H, gap: 1, color: (v) => divergingColor(v, b.scale),
        });
        tweens.push(fadeIn(b.at, 1, opacityOf(lab)));
        tweens.push(fadeIn(b.at, 1, m.setOpacity));
        tweens.push(tweenValue(b.at, 1, -12, 0, (dy) => m.moveTo(MAT_X, b.y + dy)));
        // Chips beside the first and last blocks; clickable row frames over every block.
        b.rows.forEach((_, i) => {
          const piece = trace.tokens[i];
          const frame = selectFrame(svg, MAT_X - 2, b.y + i * ROW_H - 1, matW + 2, ROW_H + 1);
          frame.setAttribute('rx', '2');
          const targets: SVGElement[] = [];
          let chipRect: SVGRectElement | null = null;
          if (bi !== 1) {
            const chip = token(svg, {
              x: MAT_X - 70, y: b.y + i * ROW_H - 1, text: shorten(piece, 7), width: 64, height: ROW_H + 1, fontSize: 9,
            });
            chipRect = chip.g.querySelector('rect')!;
            chipRect.setAttribute('stroke-width', '1');
            tweens.push(fadeIn(b.at, 1, chip.setOpacity));
            targets.push(chip.g);
          }
          targets.push(frame);
          // Only the sum-block chips take keyboard focus to avoid duplicate tab stops.
          if (bi === 2) {
            bindSelect(api, i, piece, targets, (on) => {
              setFrame(frame, on);
              chipRect?.setAttribute('stroke', on ? COLORS.yellow : COLORS.blue);
            });
          } else {
            api.onSelectionChange(() => {
              const on = api.session.current.selected === i;
              setFrame(frame, on);
              chipRect?.setAttribute('stroke', on ? COLORS.yellow : COLORS.blue);
            });
            targets.forEach((t) => {
              t.classList.add('selectable');
              t.addEventListener('click', () => api.session.select(api.session.current.selected === i ? null : i));
            });
          }
          tweens.push(fadeIn(b.at, 1, opacityOf(frame)));
        });
      });

      // Highlight the selected token's row in the PE table too.
      const rowMark = el('rect', {
        x: TABLE_X - 2, y: TABLE_Y, width: tableW + 2, height: TABLE_CELL_H, rx: 2, fill: 'none', stroke: COLORS.yellow, 'stroke-width': 2, 'pointer-events': 'none',
      }, svg);
      api.onSelectionChange(() => {
        const sel = api.session.current.selected;
        rowMark.setAttribute('opacity', sel === null ? '0' : '1');
        if (sel !== null) rowMark.setAttribute('y', String(TABLE_Y + sel * TABLE_CELL_H - 1));
      });

      return (t) => applyTweens(tweens, t);
    },
  });
}
