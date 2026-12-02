import type { Session } from '../session';
import { MAX_VISIBLE_TOKENS } from '../session';
import { applyTweens, arrow, divergingColor, el, token, tweenValue, vector, type Tween } from '../engine/svg';
import type { SceneDefinition } from '../engine/scene';
import { COLORS, MONO, bindSelect, clipRect, fadeIn, liveScene, opacityOf, selectFrame, setFrame, shorten } from './shared';

/** Value range mapped to full color for embedding vectors. */
export const EMBED_SCALE = 2.5;
const CELL_H = 6;
const STRIP_Y = 120;

export function embeddingsScene(session: Session): SceneDefinition {
  return liveScene(session, {
    title: 'Embeddings',
    duration: 9,
    steps: [
      {
        time: 0,
        caption:
          'The model starts from the integer ids. An embedding layer is a matrix E of shape V × d: row k holds the vector for token id k. These rows are parameters, adjusted during training like any other weight.',
      },
      {
        time: 2,
        caption:
          'Lookup: each id selects one row of E. This is equivalent to multiplying a one-hot vector by E, without the wasted FLOPs. Every cell is one coordinate of the vector; red is negative, blue is positive.',
      },
      {
        time: 5,
        caption:
          'The same id always retrieves the same row: at this point the embedding knows nothing about context or position. In a trained model, geometry in this space carries meaning, and related tokens end up close together. The weights in this demo are random (seeded for reproducibility), so do not expect meaningful neighbours.',
      },
      {
        time: 7,
        caption:
          'Each token is now a d-dimensional vector (GPT-2 small uses d = 768; this model uses far fewer so you can see every number). The same matrix is reused, transposed, at the output to turn the final vector back into vocabulary logits (weight tying). Click a token to see its values.',
      },
    ],
    buildFor(svg, state, api) {
      const { trace } = state;
      const n = Math.min(trace.tokens.length, MAX_VISIBLE_TOKENS);
      const d = trace.tokenEmbeddings[0].length;
      const colW = Math.min(60, 720 / n);
      const left = (800 - n * colW) / 2;
      const cellW = Math.min(colW * 0.6, 28);
      const stripH = d * CELL_H;
      const tweens: Tween[] = [];

      for (let i = 0; i < n; i++) {
        const cx = left + i * colW + colW / 2;
        const piece = trace.tokens[i];
        const chipW = colW - 6;
        const chip = token(svg, {
          x: cx - chipW / 2, y: 22, text: shorten(piece, Math.floor((chipW - 8) / 6.6)), width: chipW, height: 28, fontSize: 11,
        });
        const rect = chip.g.querySelector('rect')!;
        const idText = el('text', { x: cx, y: 68, 'text-anchor': 'middle', fill: COLORS.yellow, 'font-size': 12, 'font-family': MONO }, svg);
        idText.textContent = String(trace.tokenIds[i]);
        const arr = arrow(svg, { from: [cx, 78], to: [cx, STRIP_Y - 6], width: 2 });
        const clip = clipRect(svg, -1, -1, cellW + 2, stripH + 2);
        const strip = vector(svg, {
          x: cx - cellW / 2, y: STRIP_Y, values: trace.tokenEmbeddings[i], vertical: true, cellW, cellH: CELL_H, gap: 1,
          color: (v) => divergingColor(v, EMBED_SCALE),
        });
        strip.g.setAttribute('clip-path', `url(#${clip.id})`);
        const frame = selectFrame(svg, cx - colW / 2 + 1, 16, colW - 2, STRIP_Y + stripH - 10);
        bindSelect(api, i, piece, [chip.g, frame], (on) => {
          rect.setAttribute('stroke', on ? COLORS.yellow : COLORS.blue);
          setFrame(frame, on);
        });

        tweens.push(fadeIn(i * 0.05, 0.6, chip.setOpacity));
        tweens.push(fadeIn(0.6 + i * 0.05, 0.6, opacityOf(idText)));
        tweens.push(tweenValue(2 + i * 0.08, 0.7, 0, 1, (v) => arr.setProgress(v)));
        tweens.push(tweenValue(2.6 + i * 0.08, 1.8, 0, 1, (v) => clip.rect.setAttribute('height', String((stripH + 2) * v))));
      }

      const side = el('text', {
        transform: `translate(16 ${STRIP_Y + stripH / 2}) rotate(-90)`, 'text-anchor': 'middle', fill: COLORS.muted, 'font-size': 13,
      }, svg);
      side.textContent = `embedding dimension (d = ${d})`;
      tweens.push(fadeIn(2.6, 1, opacityOf(side)));

      const formula = el('text', { x: 400, y: 437, 'text-anchor': 'middle', fill: COLORS.muted, 'font-size': 14, 'font-family': MONO }, svg);
      formula.textContent = `x = E[id]   ·   E ∈ ℝ^(${api.session.model.tokenizer.vocab.length} × ${d})`;
      tweens.push(fadeIn(2.2, 0.8, opacityOf(formula)));

      return (t) => applyTweens(tweens, t);
    },
  });
}
