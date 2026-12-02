import { type Matrix, softmax, transpose, matmul } from '../transformer/math';
import { type Model, forward } from '../transformer/model';

/**
 * Mini training loop. The transformer body is frozen: we run the real forward
 * pass once per sentence and keep the final-layer-norm output ("features").
 * What is trained is the output layer — the unembedding matrix W [vocab, dModel]
 * and a bias b [vocab] — with real gradients of the real cross-entropy loss:
 *
 *   logits = scale · features · Wᵀ + b      (scale = logitScale / √dModel, as in forward())
 *   loss   = mean over positions of −log softmax(logits)[target]
 */

export interface Example {
  text: string;
  /** Tokens fed in: every token except the last. */
  inputTokens: string[];
  /** Tokens to predict: every token except the first (input shifted by one). */
  targetTokens: string[];
  targetIds: number[];
  /** Frozen network output for each input position [T-1, dModel]. */
  features: Matrix;
}

export interface Head {
  /** [vocab, dModel] */
  W: Matrix;
  /** [vocab] */
  b: number[];
}

export interface Grads {
  W: Matrix;
  b: number[];
}

/** Run the frozen network on `text` and package the teacher-forcing pairs. */
export function buildExample(model: Model, text: string): Example {
  const trace = forward(model, text);
  if (trace.tokens.length < 2) throw new Error('need at least two tokens to form an input/target pair');
  const n = trace.tokens.length - 1;
  return {
    text,
    inputTokens: trace.tokens.slice(0, n),
    targetTokens: trace.tokens.slice(1),
    targetIds: trace.tokenIds.slice(1),
    features: trace.finalLayerNorm.slice(0, n),
  };
}

export function logitScale(model: Model): number {
  return model.config.logitScale / Math.sqrt(model.config.dModel);
}

/** Initial head: the model's own (tied) embedding matrix and a zero bias. */
export function initialHead(model: Model): Head {
  return {
    W: model.weights.tokenEmbedding.map((r) => r.slice()),
    b: new Array<number>(model.tokenizer.vocab.length).fill(0),
  };
}

export function cloneHead(h: Head): Head {
  return { W: h.W.map((r) => r.slice()), b: h.b.slice() };
}

/** [T, vocab] logits for one example. */
export function headLogits(head: Head, features: Matrix, scale: number): Matrix {
  return matmul(features, transpose(head.W)).map((row) => row.map((v, j) => v * scale + head.b[j]));
}

export interface PositionResult {
  probs: number[];
  /** Probability assigned to the true next token. */
  targetProbability: number;
  /** −ln(targetProbability) */
  loss: number;
}

export function positionResults(head: Head, ex: Example, scale: number): PositionResult[] {
  return headLogits(head, ex.features, scale).map((row, t) => {
    const probs = softmax(row);
    const p = probs[ex.targetIds[t]];
    return { probs, targetProbability: p, loss: -Math.log(p) };
  });
}

/** Mean cross-entropy over every position of every example (the "batch"). */
export function batchLoss(head: Head, batch: Example[], scale: number): number {
  let total = 0;
  let n = 0;
  for (const ex of batch) {
    for (const r of positionResults(head, ex, scale)) {
      total += r.loss;
      n++;
    }
  }
  return total / n;
}

/**
 * Analytic gradient of `batchLoss`. For softmax + cross-entropy the gradient on
 * the logits is simply (probs − onehot(target)) / N; the chain rule then pushes it
 * back through logits = scale·h·Wᵀ + b.
 */
export function lossAndGrads(head: Head, batch: Example[], scale: number): { loss: number; grads: Grads } {
  const vocab = head.b.length;
  const dim = head.W[0].length;
  const dW: Matrix = Array.from({ length: vocab }, () => new Array<number>(dim).fill(0));
  const db = new Array<number>(vocab).fill(0);
  const n = batch.reduce((s, ex) => s + ex.targetIds.length, 0);
  let loss = 0;
  for (const ex of batch) {
    const results = positionResults(head, ex, scale);
    results.forEach((r, t) => {
      loss += r.loss / n;
      const h = ex.features[t];
      for (let v = 0; v < vocab; v++) {
        const dz = (r.probs[v] - (v === ex.targetIds[t] ? 1 : 0)) / n; // dLoss/dlogit
        if (dz === 0) continue;
        db[v] += dz;
        const row = dW[v];
        for (let d = 0; d < dim; d++) row[d] += dz * scale * h[d];
      }
    });
  }
  return { loss, grads: { W: dW, b: db } };
}

export type OptimizerKind = 'sgd' | 'adam';

export interface AdamState {
  t: number;
  mW: Matrix;
  vW: Matrix;
  mb: number[];
  vb: number[];
}

export function newAdamState(head: Head): AdamState {
  const z = () => head.W.map((r) => new Array<number>(r.length).fill(0));
  return { t: 0, mW: z(), vW: z(), mb: head.b.map(() => 0), vb: head.b.map(() => 0) };
}

/** Plain gradient descent: θ ← θ − lr·g */
export function sgdStep(head: Head, g: Grads, lr: number): void {
  head.W.forEach((row, v) => row.forEach((_, d) => (row[d] -= lr * g.W[v][d])));
  head.b.forEach((_, v) => (head.b[v] -= lr * g.b[v]));
}

export const ADAM = { beta1: 0.9, beta2: 0.999, eps: 1e-8 };

/** Adam: per-parameter step sizes from running averages of the gradient and its square. */
export function adamStep(head: Head, g: Grads, lr: number, s: AdamState): void {
  const { beta1, beta2, eps } = ADAM;
  s.t++;
  const c1 = 1 - beta1 ** s.t;
  const c2 = 1 - beta2 ** s.t;
  const upd = (m: number, v: number, grad: number): [number, number, number] => {
    const nm = beta1 * m + (1 - beta1) * grad;
    const nv = beta2 * v + (1 - beta2) * grad * grad;
    return [nm, nv, (lr * (nm / c1)) / (Math.sqrt(nv / c2) + eps)];
  };
  head.W.forEach((row, v) =>
    row.forEach((_, d) => {
      const [m, vv, delta] = upd(s.mW[v][d], s.vW[v][d], g.W[v][d]);
      s.mW[v][d] = m;
      s.vW[v][d] = vv;
      row[d] -= delta;
    }),
  );
  head.b.forEach((_, v) => {
    const [m, vv, delta] = upd(s.mb[v], s.vb[v], g.b[v]);
    s.mb[v] = m;
    s.vb[v] = vv;
    head.b[v] -= delta;
  });
}

export interface TrainerOptions {
  optimizer?: OptimizerKind;
  learningRate?: number;
}

export const DEFAULT_LR: Record<OptimizerKind, number> = { sgd: 5, adam: 0.05 };

/** Stateful wrapper used by the interactive widget. Example 0 is the visitor's "focus" sentence. */
export class Trainer {
  readonly head: Head;
  readonly initial: Head;
  optimizer: OptimizerKind;
  learningRate: number;
  stepCount = 0;
  /** Batch loss before any step, then after each step. */
  lossHistory: number[] = [];
  /** P(true next token) at the last position of the focus sentence, same indexing as lossHistory. */
  focusHistory: number[] = [];
  private adam: AdamState;
  private scale: number;

  constructor(readonly model: Model, readonly batch: Example[], opts: TrainerOptions = {}) {
    if (batch.length === 0) throw new Error('batch must contain at least one example');
    this.scale = logitScale(model);
    this.initial = initialHead(model);
    this.head = cloneHead(this.initial);
    this.adam = newAdamState(this.head);
    this.optimizer = opts.optimizer ?? 'adam';
    this.learningRate = opts.learningRate ?? DEFAULT_LR[this.optimizer];
    this.record();
  }

  get focus(): Example {
    return this.batch[0];
  }

  get loss(): number {
    return this.lossHistory[this.lossHistory.length - 1];
  }

  get focusProbability(): number {
    return this.focusHistory[this.focusHistory.length - 1];
  }

  /** Per-position results on the focus sentence with the current weights. */
  focusPositions(): PositionResult[] {
    return positionResults(this.head, this.focus, this.scale);
  }

  /** One forward + backward + update. Returns the loss measured before the update. */
  step(): number {
    const { loss, grads } = lossAndGrads(this.head, this.batch, this.scale);
    if (this.optimizer === 'sgd') sgdStep(this.head, grads, this.learningRate);
    else adamStep(this.head, grads, this.learningRate, this.adam);
    this.stepCount++;
    this.record();
    return loss;
  }

  setOptimizer(kind: OptimizerKind, lr = DEFAULT_LR[kind]): void {
    this.optimizer = kind;
    this.learningRate = lr;
    this.adam = newAdamState(this.head);
  }

  private record(): void {
    this.lossHistory.push(batchLoss(this.head, this.batch, this.scale));
    const last = this.focusPositions().at(-1)!;
    this.focusHistory.push(last.targetProbability);
  }
}

/** Fixed extra sentences that join the visitor's sentence to form a small batch. */
export const COMPANION_SENTENCES = ['the dog sat on the log .', 'the sun rises in the east .'];

export function makeTrainer(model: Model, sentence: string, opts: TrainerOptions = {}): Trainer {
  const batch = [sentence, ...COMPANION_SENTENCES].map((s) => buildExample(model, s));
  return new Trainer(model, batch, opts);
}
