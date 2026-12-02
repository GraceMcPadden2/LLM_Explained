import type { SceneDefinition } from '../engine/scene';
import { segment } from '../engine/easing';
import { arrow, el, heatColor, token } from '../engine/svg';
import { createModel } from '../transformer';
import { makeTrainer } from '../training/trainer';
import { mountTrainingLab } from './training-lab';

export const TRAINING_SENTENCE = 'the cat sat on the mat .';

const W = 800;
const H = 450;
const YELLOW = '#ffd34d';
const BLUE = '#58c4dd';
const RED = '#fc6255';
const GREEN = '#83c167';
const MUTED = '#9aa3b8';

function text(parent: Element, x: number, y: number, s: string, o: { fill?: string; size?: number; anchor?: string; mono?: boolean } = {}) {
  const t = el('text', {
    x, y, fill: o.fill ?? '#e8ebf2', 'font-size': o.size ?? 14, 'text-anchor': o.anchor ?? 'start',
    'font-family': o.mono ? 'ui-monospace, Menlo, monospace' : 'system-ui, sans-serif',
  }, parent);
  t.textContent = s;
  return t;
}

const fadeGroup = (g: SVGGElement, o: number) => g.setAttribute('opacity', String(Math.max(0, Math.min(1, o))));
/** Opacity that fades in over [a, a+d] and (optionally) out over [b, b+d]. */
const window3 = (t: number, a: number, b = Infinity, d = 0.6) => segment(t, a, d) * (1 - segment(t, b, d));

/**
 * Training chapter scene. Every number on screen (probabilities, losses, gradients)
 * is computed from the real tiny model at build time — nothing is hand-typed.
 */
export function trainingScene(): SceneDefinition {
  return {
    title: 'Training',
    duration: 36,
    width: W,
    height: H,
    steps: [
      { time: 0, caption: 'Teacher forcing: we feed the model a real sentence and ask it to predict the next token at every position at once. The input is the sentence without its last token; the target is the same sentence shifted left by one.' },
      { time: 5.5, caption: 'The model’s real logits become probabilities with softmax. Cross-entropy loss at each position is −ln p, where p is the probability it gave the true next token. This model is untrained, so p is tiny and the loss is large.' },
      { time: 11, caption: 'The mean over positions is the single number training tries to push down. In real training that mean runs over a batch: many sentences per step, so one unlucky sentence does not yank the weights around.' },
      { time: 13.5, caption: 'Backward pass: the loss is a chain of simple operations. Going backwards through that chain, each step multiplies by its local slope (the chain rule), telling every number how much it contributed to the loss.' },
      { time: 18, caption: 'For softmax + cross-entropy the gradient at the logits is just p − onehot(target). Green bars: raise this logit. Red bars: lower it. These are real values from the first position.' },
      { time: 22, caption: 'Optimizer update: nudge each weight against its gradient, w ← w − learning rate × gradient. Repeat, and the weights roll downhill on the loss surface (schematic).' },
      { time: 27, caption: 'The learning rate sets the step size. Too small is slow; too big overshoots and bounces. Adam keeps the same downhill direction but rescales each weight’s step using running averages of its gradient.' },
      { time: 32, caption: 'Skipped for simplicity: here only the output layer is trained and the rest is frozen. Real training backpropagates through every layer, over billions of tokens, with warmup and decay on the learning rate, dropout, gradient clipping and many GPUs.' },
    ],
    build(svg) {
      const model = createModel();
      const trainer = makeTrainer(model, TRAINING_SENTENCE, { optimizer: 'sgd' });
      const ex = trainer.focus;
      const positions = trainer.focusPositions();
      const vocab = model.tokenizer.vocab;
      const n = ex.inputTokens.length;
      const colX = (i: number) => 44 + i * 90;
      const meanLoss = trainer.focusPositions().reduce((s, r) => s + r.loss, 0) / n;

      // ---- Part A: teacher forcing + per-position loss -------------------------------------
      const A = el('g', {}, svg);
      text(A, 20, 30, 'Teacher forcing', { fill: YELLOW, size: 20 });
      text(A, 20, 62, 'input (sentence without its last token)', { fill: MUTED, size: 13 });
      const inputs = ex.inputTokens.map((tk, i) => token(A, { x: colX(i), y: 72, text: tk, height: 30 }));
      text(A, 20, 152, 'target (shifted left by one)', { fill: MUTED, size: 13 });
      const targets = ex.targetTokens.map((tk, i) => token(A, { x: colX(i), y: 162, text: tk, color: YELLOW, height: 30 }));
      const links = ex.inputTokens.map((_, i) => arrow(A, { from: [colX(i) + 26, 106], to: [colX(i) + 26, 156], width: 2 }));

      const probLabel = text(A, 20, 232, 'probability the model gave the true next token', { fill: MUTED, size: 13 });
      const barH = 80;
      const bars = positions.map((r, i) => {
        const g = el('g', {}, A);
        const h = Math.max(2, r.targetProbability * barH);
        el('rect', { x: colX(i) + 8, y: 246, width: 36, height: barH, rx: 3, fill: '#151922' }, g);
        el('rect', { x: colX(i) + 8, y: 246 + barH - h, width: 36, height: h, rx: 3, fill: heatColor(Math.sqrt(r.targetProbability), 0, 1) }, g);
        text(g, colX(i) + 26, 246 + barH + 15, r.targetProbability < 0.001 ? '<0.001' : r.targetProbability.toFixed(3), { anchor: 'middle', size: 11, mono: true, fill: MUTED });
        return g;
      });
      const lossLabel = text(A, 20, 366, 'loss at each position = −ln p', { fill: MUTED, size: 13 });
      const losses = positions.map((r, i) => text(A, colX(i) + 26, 392, r.loss.toFixed(2), { anchor: 'middle', fill: RED, size: 16, mono: true }));
      const mean = text(A, 20, 430, `mean loss = ${meanLoss.toFixed(2)}`, { fill: YELLOW, size: 20, mono: true });
      const batchNote = text(A, 330, 430, `(this step's batch: ${trainer.batch.length} sentences)`, { fill: MUTED, size: 13 });

      // ---- Part B: backward pass ------------------------------------------------------------
      const B = el('g', {}, svg);
      text(B, 20, 30, 'Backward pass', { fill: YELLOW, size: 20 });
      const nodes = [
        ['features h', 'frozen network output'],
        ['logits z', 's·h·Wᵀ + b'],
        ['probs p', 'softmax(z)'],
        ['loss L', '−ln p[target]'],
      ];
      const nodeX = (i: number) => 30 + i * 215;
      nodes.forEach(([title, sub], i) => {
        el('rect', { x: nodeX(i), y: 70, width: 110, height: 56, rx: 8, fill: '#151922', stroke: BLUE, 'stroke-width': 2 }, B);
        text(B, nodeX(i) + 55, 94, title, { anchor: 'middle', size: 15 });
        text(B, nodeX(i) + 55, 114, sub, { anchor: 'middle', size: 12, fill: MUTED, mono: true });
      });
      text(B, 20, 62, 'forward →', { fill: BLUE, size: 13 });
      const fwd = [0, 1, 2].map((i) => arrow(B, { from: [nodeX(i) + 114, 98], to: [nodeX(i + 1) - 4, 98], color: BLUE, width: 2 }));
      text(B, 20, 160, '← backward', { fill: RED, size: 13 });
      const back = [2, 1, 0].map((i) => arrow(B, { from: [nodeX(i + 1) - 4, 140], to: [nodeX(i) + 114, 140], color: RED, width: 2 }));
      const mid = (i: number) => nodeX(i) + 110 + (215 - 110) / 2;
      const gradLabels = [
        text(B, mid(2), 166, '∂L/∂p = −1/p', { anchor: 'middle', size: 11, fill: RED, mono: true }),
        text(B, mid(1), 184, '∂L/∂z = p − onehot', { anchor: 'middle', size: 11, fill: RED, mono: true }),
        text(B, mid(0), 166, '∂L/∂W = ∂L/∂zᵀ·h', { anchor: 'middle', size: 11, fill: RED, mono: true }),
      ];
      // Real gradient at the logits for position 0: top-5 predicted tokens plus the true target.
      const r0 = positions[0];
      const t0 = ex.targetIds[0];
      const shown = [...new Set([t0, ...r0.probs.map((p, id) => [p, id] as const).sort((a, b) => b[0] - a[0]).slice(0, 5).map(([, id]) => id)])];
      const grads = shown.map((id) => r0.probs[id] - (id === t0 ? 1 : 0));
      const B2 = el('g', {}, svg);
      text(B2, 20, 214, `Gradient at the logits, position 1 ("${ex.inputTokens[0]}" → "${ex.targetTokens[0]}")`, { fill: MUTED, size: 13 });
      const zeroY = 330;
      el('line', { x1: 40, x2: 760, y1: zeroY, y2: zeroY, stroke: '#2a3142', 'stroke-width': 1 }, B2);
      const bw = 70;
      const gx = (i: number) => 70 + i * 115;
      shown.forEach((id, i) => {
        const g = grads[i];
        const h = Math.max(2, Math.abs(g) * 70);
        el('rect', {
          x: gx(i), y: g < 0 ? zeroY : zeroY - h, width: bw, height: h, rx: 3, fill: g < 0 ? GREEN : RED,
        }, B2);
        text(B2, gx(i) + bw / 2, g < 0 ? zeroY + h + 16 : zeroY - h - 6, g.toFixed(3), { anchor: 'middle', size: 12, mono: true, fill: g < 0 ? GREEN : RED });
        text(B2, gx(i) + bw / 2, zeroY + (g < 0 ? h + 36 : 22), vocab[id] + (id === t0 ? ' (target)' : ''), { anchor: 'middle', size: 12, mono: true, fill: id === t0 ? YELLOW : '#e8ebf2' });
      });
      text(B2, 20, 430, 'green = increase this logit · red = decrease it · averaged over every position and sentence in the batch', { fill: MUTED, size: 12 });

      // ---- Part C: optimizer ----------------------------------------------------------------
      const C = el('g', {}, svg);
      text(C, 20, 30, 'Optimizer update', { fill: YELLOW, size: 20 });
      text(C, 20, 54, 'loss vs. one weight (schematic)', { fill: MUTED, size: 13 });
      const wStar = 400;
      const lossAt = (x: number) => 380 - 0.0033 * (x - wStar) ** 2;
      const pts: string[] = [];
      for (let x = 100; x <= 700; x += 10) pts.push(`${x},${lossAt(x)}`);
      el('polyline', { points: pts.join(' '), fill: 'none', stroke: BLUE, 'stroke-width': 3 }, C);
      const ball = el('circle', { r: 11, fill: YELLOW }, C);
      const pathLine = el('polyline', { fill: 'none', stroke: YELLOW, 'stroke-width': 2, 'stroke-dasharray': '4 4' }, C);
      const ballRed = el('circle', { r: 9, fill: RED }, C);
      const pathRed = el('polyline', { fill: 'none', stroke: RED, 'stroke-width': 2, 'stroke-dasharray': '4 4' }, C);
      // Gradient descent on f: w ← w − lr·f'(w). `rate` = lr·curvature (<1 smooth, >1 overshoot).
      const descend = (w0: number, rate: number, steps: number) => {
        const out = [w0];
        for (let i = 0; i < steps; i++) out.push(out[i] - rate * (out[i] - wStar));
        return out;
      };
      const good = descend(150, 0.45, 8);
      const bad = descend(150, 1.85, 6);
      const pos = (path: number[], u: number) => {
        const i = Math.min(path.length - 2, Math.floor(u));
        const fr = u - i;
        const w = path[i] + (path[i + 1] - path[i]) * fr;
        return [w, lossAt(w)] as const;
      };
      const polyUpTo = (path: number[], u: number) => {
        const out: string[] = [];
        const whole = Math.floor(u);
        for (let i = 0; i <= whole && i < path.length; i++) out.push(`${path[i]},${lossAt(path[i])}`);
        const [x, y] = pos(path, u);
        out.push(`${x},${y}`);
        return out.join(' ');
      };
      const formula = text(C, 20, 430, 'w ← w − learning_rate × gradient', { fill: YELLOW, size: 18, mono: true });
      const lrLabel = text(C, 400, 80, '', { anchor: 'middle', size: 14, fill: YELLOW });
      const adamLabel = text(C, 780, 430, 'Adam: step ≈ lr · (avg gradient) / √(avg gradient²)', { anchor: 'end', size: 12, fill: MUTED, mono: true });

      return (t) => {
        fadeGroup(A, window3(t, 0, 13));
        fadeGroup(B, window3(t, 13.5, 22));
        fadeGroup(B2, window3(t, 18, 22));
        fadeGroup(C, window3(t, 22, Infinity));

        inputs.forEach((p, i) => p.setOpacity(segment(t, 0.3 + i * 0.15, 0.5)));
        targets.forEach((p, i) => p.setOpacity(segment(t, 2.2 + i * 0.15, 0.5)));
        links.forEach((a, i) => a.setProgress(segment(t, 2.4 + i * 0.15, 0.5)));
        probLabel.setAttribute('opacity', String(segment(t, 5.5, 0.4)));
        bars.forEach((g, i) => g.setAttribute('opacity', String(segment(t, 5.8 + i * 0.2, 0.5))));
        lossLabel.setAttribute('opacity', String(segment(t, 8, 0.4)));
        losses.forEach((l, i) => l.setAttribute('opacity', String(segment(t, 8.2 + i * 0.15, 0.4))));
        mean.setAttribute('opacity', String(segment(t, 10.5, 0.5)));
        batchNote.setAttribute('opacity', String(segment(t, 11.2, 0.5)));

        fwd.forEach((a, i) => a.setProgress(segment(t, 13.8 + i * 0.3, 0.5)));
        back.forEach((a, i) => a.setProgress(segment(t, 15 + i * 0.8, 0.8)));
        gradLabels.forEach((l, i) => l.setAttribute('opacity', String(segment(t, 15.8 + i * 0.8, 0.4))));

        const u = segment(t, 22.5, 4, (x) => x) * (good.length - 1);
        const [bx, by] = pos(good, u);
        ball.setAttribute('cx', String(bx));
        ball.setAttribute('cy', String(by));
        pathLine.setAttribute('points', polyUpTo(good, u));
        const ur = segment(t, 27.5, 3.5, (x) => x) * (bad.length - 1);
        const [rx, ry] = pos(bad, ur);
        ballRed.setAttribute('cx', String(rx));
        ballRed.setAttribute('cy', String(ry));
        const redOn = segment(t, 27, 0.4);
        ballRed.setAttribute('opacity', String(redOn));
        pathRed.setAttribute('opacity', String(redOn));
        pathRed.setAttribute('points', polyUpTo(bad, ur));
        lrLabel.textContent = t < 27 ? 'small learning rate: smooth descent' : 'too-large learning rate (red): overshoots and bounces';
        lrLabel.setAttribute('fill', t < 27 ? YELLOW : RED);
        formula.setAttribute('opacity', String(segment(t, 22.5, 0.5)));
        adamLabel.setAttribute('opacity', String(segment(t, 29, 0.5)));
      };
    },
  };
}

export const trainingChapter = {
  id: 'training',
  title: 'Training',
  summary: 'The model learns by predicting the next token, measuring its mistake, and adjusting its weights.',
  scene: trainingScene(),
  extra: mountTrainingLab,
};
