import type { SceneDefinition } from '../engine/scene';
import { segment } from '../engine/easing';
import { divergingColor, el, mixColor, vector } from '../engine/svg';
import type { Session } from '../session';
import { type Candidate, formatProbability } from '../sampling/sampling';
import { mountOutputPanel } from './output-panel';
import { COLORS, MONO, liveScene, shorten } from './shared';

/** Candidate rows drawn in the scene (and listed in the panel). */
export const SHOWN_CANDIDATES = 12;

const ROW_Y0 = 84;
const ROW_PITCH = 26;
const ROW_H = 19;
const STRIP_X = 150;
const CELL = 5;
const BAR_X = 420;
const BAR_W = 250;
const VALUE_X = 684;
const H_SCALE = 3;
const E_SCALE = 2.5;

/** Beat times (seconds) shared by captions and the frame function. */
const T = { hIn: 0, rows: 2.5, softmax: 7.5, cut: 11.5, sample: 14.5, end: 17 };

function label(parent: Element, x: number, y: number, s: string, o: { fill?: string; size?: number; anchor?: string } = {}): SVGTextElement {
  const t = el('text', {
    x, y, fill: o.fill ?? COLORS.muted, 'font-size': o.size ?? 13, 'text-anchor': o.anchor ?? 'start', 'font-family': MONO,
  }, parent);
  t.textContent = s;
  return t;
}

const setOpacity = (node: Element, o: number) => node.setAttribute('opacity', String(Math.max(0, Math.min(1, o))));

/** Value text shown on a row at time `t` (exported so tests can check it against the distribution). */
export function rowValueText(c: Candidate, t: number): string {
  if (t < T.softmax + 1) return c.logit.toFixed(2);
  if (t < T.cut + 0.5) return formatProbability(c.baseProbability);
  return c.kept ? formatProbability(c.probability) : 'cut';
}

export function outputScene(session: Session): SceneDefinition {
  return liveScene(session, {
    title: 'Output: logits, softmax and the next token',
    duration: T.end,
    rebuildOn: ['sampling'],
    steps: [
      {
        time: 0,
        caption:
          'After the last block and a final layer norm, each position holds a vector. Only the last position matters for predicting what comes next: this is its final hidden state h, the model’s whole understanding of the sentence so far squeezed into d numbers.',
      },
      {
        time: T.rows - 0.4,
        caption:
          'Unembedding: to score every token in the vocabulary, take the dot product of h with that token’s embedding row (this model ties the output matrix to the input embedding, so it reuses E). Each dot product is one logit: a raw score, positive or negative, with no upper limit. The model computes V of them; we show the 12 highest.',
      },
      {
        time: T.softmax - 0.3,
        caption:
          'Softmax turns logits into probabilities: divide each logit by the temperature T, exponentiate so everything is positive, then divide by the sum over all V tokens so the result adds up to 1. Low T exaggerates gaps (confident), high T flattens them (adventurous).',
      },
      {
        time: T.cut - 0.3,
        caption:
          'Top-k keeps only the k most likely tokens. Top-p (nucleus) then keeps the smallest group whose probabilities add up to p. Everything cut is set to zero and the survivors are renormalized to sum to 1. Drag the sliders below to watch this happen.',
      },
      {
        time: T.sample - 0.3,
        caption:
          'Sampling: draw a random number between 0 and 1 and see which token’s slice of the probability line it lands in. Likelier tokens own wider slices. Press “Generate next token” below to append the result to your sentence and run the whole model again.',
      },
    ],
    buildFor(svg, state, api) {
      const { trace, distribution: dist } = state;
      const model = api.session.model;
      const rows = dist.candidates.slice(0, SHOWN_CANDIDATES);
      const n = rows.length;
      const last = trace.tokens.length - 1;
      const lastPiece = trace.tokens[last].replaceAll('▁', '');
      const { temperature, topK, topP } = dist.settings;
      const vocabSize = model.tokenizer.vocab.length;

      const title = label(svg, 20, 24, '', { fill: COLORS.yellow, size: 16 });
      title.setAttribute('font-family', 'system-ui, sans-serif');

      // Final hidden state of the last position.
      const hLabel = label(svg, STRIP_X, 46, `h: final hidden state of “${shorten(lastPiece, 12)}” (position ${last + 1}, d = ${trace.finalLayerNorm[last].length})`);
      const hStrip = vector(svg, {
        x: STRIP_X, y: 52, values: trace.finalLayerNorm[last].slice(0, 48), cellW: CELL, cellH: 14, gap: 0,
        color: (v) => divergingColor(v, H_SCALE),
      });
      const colEmbed = label(svg, STRIP_X, 76, 'E[token] (its embedding row)');
      const colScore = label(svg, BAR_X, 76, 'logit z = h · E[token] × scale');
      const colProb = label(svg, BAR_X, 76, 'probability');

      // Bars share one probability scale so renormalized bars can only grow.
      const pScale = Math.max(...rows.map((c) => Math.max(c.baseProbability, c.probability)));
      const zs = rows.map((c) => c.logit);
      const lo = Math.min(0, ...zs);
      const hi = Math.max(0, ...zs);
      const xLogit = (z: number) => BAR_X + ((z - lo) / (hi - lo || 1)) * BAR_W;
      const x0 = xLogit(0);

      type Row = {
        c: Candidate;
        y: number;
        g: SVGGElement;
        strip: ReturnType<typeof vector>;
        bar: SVGRectElement;
        value: SVGTextElement;
        frame: SVGRectElement;
        name: SVGTextElement;
      };
      const els: Row[] = rows.map((c, i) => {
        const y = ROW_Y0 + i * ROW_PITCH;
        const g = el('g', {}, svg);
        const name = label(g, STRIP_X - 10, y + 15, shorten(c.token, 9), { fill: COLORS.text, anchor: 'end' });
        const strip = vector(g, {
          x: STRIP_X, y: y + 1, values: model.weights.tokenEmbedding[c.id].slice(0, 48), cellW: CELL, cellH: ROW_H - 2, gap: 0,
          color: (v) => divergingColor(v, E_SCALE),
        });
        const bar = el('rect', { x: x0, y: y + 1, width: 0, height: ROW_H - 2, rx: 3, fill: COLORS.blue }, g);
        const value = label(g, VALUE_X, y + 15, '', { fill: COLORS.text });
        const frame = el('rect', {
          x: 10, y: y - 3, width: 780, height: ROW_H + 6, rx: 6, fill: 'transparent', stroke: 'none', 'stroke-width': 2,
          'pointer-events': 'all', class: 'selectable', role: 'button', tabindex: 0,
          'aria-label': `Inspect candidate ${c.token}`,
        }, g);
        const pick = () => api.session.selectCandidate(c.id);
        frame.addEventListener('click', pick);
        frame.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter' || ev.key === ' ') {
            ev.preventDefault();
            ev.stopPropagation();
            pick();
          }
        });
        return { c, y, g, strip, bar, value, frame, name };
      });
      api.onChange('candidate', () => {
        els.forEach(({ c, frame }) => {
          const on = api.session.current.candidate === c.id;
          frame.setAttribute('stroke', on ? COLORS.yellow : 'none');
          frame.setAttribute('aria-pressed', String(on));
        });
      });

      // Cumulative probability line used for the sampling step.
      const lineY = ROW_Y0 + n * ROW_PITCH + 8;
      const lineG = el('g', {}, svg);
      const lineLabel = label(lineG, 20, lineY + 11, 'sampling line', { size: 12 });
      void lineLabel;
      const keptRows = dist.candidates.slice(0, dist.keptCount);
      const total = keptRows.reduce((s, c) => s + c.probability, 0) || 1;
      let acc = 0;
      const slices = keptRows.map((c, i) => {
        const x = STRIP_X + (acc / total) * (VALUE_X + 70 - STRIP_X);
        const w = (c.probability / total) * (VALUE_X + 70 - STRIP_X);
        acc += c.probability;
        const r = el('rect', {
          x, y: lineY, width: Math.max(0, w - 1), height: 14, fill: mixColor('#3b8fd9', '#58c4dd', (i % 2) * 0.8),
        }, lineG);
        return r;
      });
      el('rect', { x: STRIP_X, y: lineY, width: VALUE_X + 70 - STRIP_X, height: 14, rx: 3, fill: 'none', stroke: COLORS.muted }, lineG);
      const u = el('line', { x1: 0, x2: 0, y1: lineY - 4, y2: lineY + 18, stroke: COLORS.yellow, 'stroke-width': 3 }, lineG);
      const uLabel = label(lineG, 0, lineY + 34, 'u', { fill: COLORS.yellow, size: 12, anchor: 'middle' });
      uLabel.textContent = 'random u';
      const uTarget = STRIP_X + 0.37 * (VALUE_X + 70 - STRIP_X);

      const foot = label(svg, 20, 446, '', { size: 13 });
      const restMass = 1 - dist.candidates.slice(0, n).reduce((s, c) => s + c.baseProbability, 0);

      return (t) => {
        title.textContent =
          t < T.rows - 0.4 ? 'Final hidden state'
            : t < T.softmax - 0.3 ? 'Unembedding: hidden state → logits'
              : t < T.cut - 0.3 ? 'Softmax: logits → probabilities'
                : t < T.sample - 0.3 ? 'Top-k and top-p: cut and renormalize'
                  : 'Sampling the next token';
        const hOn = segment(t, T.hIn, 1);
        setOpacity(hLabel, hOn);
        setOpacity(hStrip.g, hOn);
        const showRows = segment(t, T.rows - 0.6, 0.6);
        setOpacity(colEmbed, showRows * (1 - segment(t, T.softmax, 0.8)));
        const soft = segment(t, T.softmax, 2);
        setOpacity(colScore, showRows * (1 - segment(t, T.softmax, 0.4)));
        setOpacity(colProb, segment(t, T.softmax + 0.4, 0.4));
        const cut = segment(t, T.cut, 1.5);

        els.forEach((r, i) => {
          const { c } = r;
          const appear = segment(t, T.rows + i * 0.18, 0.6);
          const grow = segment(t, T.rows + 1.2 + i * 0.18, 0.8);
          setOpacity(r.g, appear);
          setOpacity(r.strip.g, 1 - 0.85 * segment(t, T.softmax, 0.8));
          // Bar edges: logit space (left of / right of zero) → probability space (from the left edge).
          const logitEnd = x0 + (xLogit(c.logit) - x0) * grow;
          const probEnd = BAR_X + (c.baseProbability / pScale) * BAR_W;
          const finalEnd = BAR_X + (c.probability / pScale) * BAR_W;
          const start = x0 + (BAR_X - x0) * soft;
          let end = logitEnd + (probEnd - logitEnd) * soft;
          end = end + ((c.kept ? finalEnd : probEnd) - end) * cut;
          r.bar.setAttribute('x', String(Math.min(start, end)));
          r.bar.setAttribute('width', String(Math.abs(end - start)));
          r.bar.setAttribute('fill', c.logit < 0 ? mixColor('#fc6255', COLORS.blue, soft) : COLORS.blue);
          r.bar.setAttribute('opacity', String(c.kept ? 1 : 1 - 0.75 * cut));
          setOpacity(r.name, c.kept ? 1 : 1 - 0.6 * cut);
          r.value.textContent = rowValueText(c, t);
          setOpacity(r.value, grow * (c.kept ? 1 : 1 - 0.5 * cut));
        });

        const lineOn = segment(t, T.sample, 0.8);
        setOpacity(lineG, lineOn);
        u.setAttribute('x1', String(STRIP_X + (uTarget - STRIP_X) * segment(t, T.sample + 0.6, 1.6)));
        u.setAttribute('x2', u.getAttribute('x1')!);
        uLabel.setAttribute('x', u.getAttribute('x1')!);
        slices.forEach((s) => s.setAttribute('opacity', '1'));

        foot.textContent =
          t < T.rows - 0.4 ? `h comes from layer norm of the last block's output; V = ${vocabSize} tokens in the vocabulary`
            : t < T.softmax - 0.3 ? `z = (h · E[token]) × ${(model.config.logitScale / Math.sqrt(model.config.dModel)).toFixed(3)}   (showing 12 of ${vocabSize})`
              : t < T.cut - 0.3 ? `p = e^(z/T) / Σ e^(z/T),  T = ${temperature.toFixed(2)};  other ${vocabSize - n} tokens share ${formatProbability(Math.max(0, restMass))}`
                : t < T.sample - 0.3 ? `top-k = ${topK}, top-p = ${topP.toFixed(2)}: kept ${dist.keptCount}, renormalized to sum to 100%`
                  : `kept tokens' slices add up to 100%; a random u picks the winner`;
      };
    },
  });
}

export const outputChapter = (session: Session) => ({
  id: 'output',
  title: 'Output',
  summary: 'The final vector is turned into probabilities over the vocabulary, and one token is sampled.',
  scene: outputScene(session),
  extra: () => mountOutputPanel(session),
});

