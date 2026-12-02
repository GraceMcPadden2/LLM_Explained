import type { SceneDefinition } from '../engine/scene';
import { placeholderScene } from './placeholder';
import { blockOverviewScene } from './blockOverview';
import { multiHeadScene } from './multiHead';
import { mlpScene } from './mlp';
import { residualScene } from './residual';

export interface Chapter {
  id: string;
  title: string;
  summary: string;
  scene: SceneDefinition;
}

/** Real scenes by chapter id; chapters without one still use the placeholder. */
const SCENES: Record<string, () => SceneDefinition> = {
  'transformer-block': blockOverviewScene,
  'multi-head': multiHeadScene,
  mlp: mlpScene,
  'residual-layernorm': residualScene,
};

export const chapters: Chapter[] = [
  ['tokenization', 'Tokenization', 'Text is split into tokens, the units the model reads.', ['The', 'cat', 'sat']],
  ['embeddings', 'Embeddings', 'Each token ID becomes a vector that encodes meaning.', ['cat', 'dog', 'car']],
  ['positional-encoding', 'Positional Encoding', 'Position information is mixed in so word order matters.', ['The', 'cat', 'sat']],
  ['attention', 'Attention', 'Tokens look at each other to decide what is relevant.', ['The', 'cat', 'sat']],
  ['transformer-block', 'The Transformer Block', 'Zoom out: one block is attention, an MLP, and the residual and normalization plumbing around them.', []],
  ['multi-head', 'Multi-Head Attention', 'Several attention heads capture different relationships in parallel.', []],
  ['mlp', 'MLP', 'A feed-forward network transforms each token on its own.', ['x', 'W₁', 'W₂']],
  ['residual-layernorm', 'Residuals & Layer Norm', 'Skip connections and normalization keep deep stacks stable.', ['x', '+', 'norm']],
  ['output', 'Output', 'The final vector is turned into probabilities over the vocabulary.', ['logits', 'softmax', 'next']],
  ['training', 'Training', 'The model learns by predicting the next token and adjusting its weights.', ['predict', 'loss', 'update']],
].map(([id, title, summary, words]) => ({
  id: id as string,
  title: title as string,
  summary: summary as string,
  scene: SCENES[id as string]?.() ?? placeholderScene(title as string, words as string[]),
}));
