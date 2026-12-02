import type { Session } from '../session';
import { MAX_VISIBLE_TOKENS } from '../session';
import { applyTweens, el, token, tokenWidth, tweenValue, type Tween } from '../engine/svg';
import type { SceneDefinition } from '../engine/scene';
import { COLORS, MONO, bindSelect, fadeIn, liveScene, opacityOf, wrapRows } from './shared';

const CHAR_W = 13.2; // monospace advance at 22px
const ROW_PITCH = 74;

export function tokenizationScene(session: Session): SceneDefinition {
  return liveScene(session, {
    title: 'Tokenization',
    duration: 8,
    steps: [
      {
        time: 0,
        caption:
          'Your sentence arrives as a string of characters. A network can only do arithmetic on numbers, so the first job is to cut the text into discrete tokens drawn from a fixed vocabulary.',
      },
      {
        time: 1,
        caption:
          'The cuts come from byte-pair encoding (BPE): start from single characters and repeatedly merge the most frequent adjacent pair. Frequent words end up as one token; rare words fall apart into subword pieces. The text is lower-cased first, and ▁ marks the start of a word. This vocabulary is learned from a small bundled corpus, so it is far smaller than a production one.',
      },
      {
        time: 4,
        caption:
          'Each piece is looked up in the vocabulary and replaced by its integer id. From here on the model never sees letters, only ids, so spelling, spacing and rare words are all decided by this step. Try a long or misspelled word and watch it shatter into pieces.',
      },
      {
        time: 6.5,
        caption:
          'The output is a sequence of T ids drawn from a vocabulary of V entries. That sequence is the only thing the rest of the network ever sees. Click any token to inspect it.',
      },
    ],
    buildFor(svg, state, api) {
      const { trace, spans, effectiveText } = state;
      const n = Math.min(trace.tokens.length, MAX_VISIBLE_TOKENS);
      const tweens: Tween[] = [];

      // The sentence, with each character on a known monospace grid.
      const chars = [...effectiveText];
      const textW = chars.length * CHAR_W;
      const x0 = 400 - textW / 2;
      const sentence = el('text', {
        x: x0, y: 58, fill: COLORS.text, 'font-size': 22, 'font-family': MONO, textLength: textW, lengthAdjust: 'spacing',
        style: 'white-space: pre',
      }, svg);
      sentence.textContent = effectiveText;
      tweens.push(fadeIn(0, 0.8, opacityOf(sentence)));
      tweens.push(tweenValue(1.8, 1.2, 1, 0.3, opacityOf(sentence)));

      // Cut marks between pieces.
      const cuts = el('g', {}, svg);
      for (let i = 1; i < n; i++) {
        const pos = spans[i].start;
        if (pos !== spans[i - 1].end) continue; // whitespace gap: no mark needed
        el('line', { x1: x0 + pos * CHAR_W - 1, x2: x0 + pos * CHAR_W - 1, y1: 36, y2: 68, stroke: COLORS.yellow, 'stroke-width': 2 }, cuts);
      }
      tweens.push(fadeIn(1, 0.6, opacityOf(cuts)));

      // Final token layout.
      const pieces = trace.tokens.slice(0, n);
      const widths = pieces.map((p) => tokenWidth(p));
      const slots = wrapRows(widths, 720, 12, 400);
      pieces.forEach((piece, i) => {
        const { x, row } = slots[i];
        const y = 120 + row * ROW_PITCH;
        const span = spans[i];
        const fromX = x0 + span.start * CHAR_W + ((span.end - span.start) * CHAR_W - widths[i]) / 2;
        const pill = token(svg, { x: fromX, y: 38, text: piece });
        const rect = pill.g.querySelector('rect')!;
        const idText = el('text', {
          x: x + widths[i] / 2, y: y + 54, 'text-anchor': 'middle', fill: COLORS.yellow, 'font-size': 14, 'font-family': MONO,
        }, svg);
        idText.textContent = String(trace.tokenIds[i]);
        const delay = 1.8 + i * 0.1;
        tweens.push(tweenValue(delay, 1.4, 0, 1, (v) => {
          pill.moveTo(fromX + (x - fromX) * v, 38 + (y - 38) * v);
          pill.setOpacity(v === 0 ? 0 : 1);
        }));
        tweens.push(fadeIn(4 + i * 0.1, 0.8, opacityOf(idText)));
        bindSelect(api, i, piece, [pill.g], (on) => {
          rect.setAttribute('stroke', on ? COLORS.yellow : COLORS.blue);
          rect.setAttribute('stroke-width', on ? '3' : '2');
        });
      });

      const extra = trace.tokens.length - n;
      const stat = el('text', { x: 400, y: 430, 'text-anchor': 'middle', fill: COLORS.muted, 'font-size': 14, 'font-family': MONO }, svg);
      stat.textContent =
        `${trace.tokens.length} tokens · vocabulary of ${api.session.model.tokenizer.vocab.length} entries` +
        (extra > 0 ? ` · showing first ${n}` : '') +
        (state.usingExample ? ' · (example sentence)' : '');
      tweens.push(fadeIn(6.5, 0.8, opacityOf(stat)));

      return (t) => applyTweens(tweens, t);
    },
  });
}
