import type { SceneDefinition } from '../engine/scene';
import { applyTweens, arrow, el, matrix, token, tweenValue, vector, type Tween } from '../engine/svg';

/**
 * Placeholder scene exercising every primitive: tokens slide in, become a
 * vector, then a matrix heatmap. Real chapters replace this with their own
 * SceneDefinition.
 */
export function placeholderScene(title: string, words: string[]): SceneDefinition {
  return {
    title,
    duration: 6,
    steps: [
      { time: 0, caption: `Placeholder: the “${title}” animation will go here. Here are the input tokens.` },
      { time: 2, caption: 'Each token is turned into a vector of numbers (shown as a heatmap row).' },
      { time: 4, caption: 'Stacking the vectors gives a matrix, the form the next stage works with.' },
    ],
    build(svg) {
      const label = el('text', { x: 400, y: 40, 'text-anchor': 'middle', fill: '#ffd34d', 'font-size': 22 }, svg);
      label.textContent = title;

      const toks = words.map((w, i) => token(svg, { x: 120 + i * 170, y: 100, text: w }));
      const vecs = words.map((_, i) =>
        vector(svg, { x: 120 + i * 170, y: 190, values: [0.2 + i * 0.2, 0.9 - i * 0.2, 0.5, 0.1 + i * 0.25], cell: 24 }),
      );
      const arrows = words.map((_, i) => arrow(svg, { from: [150 + i * 170, 140], to: [150 + i * 170, 185] }));
      const mat = matrix(svg, {
        x: 250,
        y: 300,
        rows: words.map((_, i) => [0.2 + i * 0.2, 0.9 - i * 0.2, 0.5, 0.1 + i * 0.25, 0.3, 0.7]),
        cell: 26,
      });

      const tweens: Tween[] = [];
      toks.forEach((tk, i) => {
        tweens.push(tweenValue(i * 0.3, 0.7, -60, 0, (v) => tk.moveTo(120 + i * 170 + v, 100)));
        tweens.push(tweenValue(i * 0.3, 0.7, 0, 1, (v) => tk.setOpacity(v)));
        tweens.push(tweenValue(2 + i * 0.2, 0.6, 0, 1, (v) => arrows[i].setProgress(v)));
        tweens.push(tweenValue(2.2 + i * 0.2, 0.6, 0, 1, (v) => vecs[i].setOpacity(v)));
      });
      tweens.push(tweenValue(4, 0.8, 0, 1, (v) => mat.setOpacity(v)));

      return (t) => applyTweens(tweens, t);
    },
  };
}
