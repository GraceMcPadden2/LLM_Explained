import type { SceneDefinition } from '../engine/scene';
import { type Session, getSession } from '../session';
import { createTokenDetail } from '../ui/tokenDetail';
import { embeddingsScene } from './embeddings';
import { placeholderScene } from './placeholder';
import { positionalScene } from './positional';
import { tokenizationScene } from './tokenization';

export interface Chapter {
  id: string;
  title: string;
  summary: string;
  scene: SceneDefinition;
  /** Optional extra content rendered under the scene (e.g. the token detail panel). */
  panel?: () => HTMLElement;
}

/** Chapters that run on the shared sentence. */
export function inputChapters(session: Session): Chapter[] {
  const panel = () => createTokenDetail(session);
  return [
    {
      id: 'tokenization',
      title: 'Tokenization',
      summary: 'Text is split into tokens, the units the model reads.',
      scene: tokenizationScene(session),
      panel,
    },
    {
      id: 'embeddings',
      title: 'Embeddings',
      summary: 'Each token ID becomes a vector that encodes meaning.',
      scene: embeddingsScene(session),
      panel,
    },
    {
      id: 'positional-encoding',
      title: 'Positional Encoding',
      summary: 'Position information is mixed in so word order matters.',
      scene: positionalScene(session),
      panel,
    },
  ];
}

const upcoming: [string, string, string, string[]][] = [
  ['attention', 'Attention', 'Tokens look at each other to decide what is relevant.', ['The', 'cat', 'sat']],
  ['multi-head', 'Multi-Head Attention', 'Several attention heads capture different relationships in parallel.', ['head 1', 'head 2', 'head 3']],
  ['mlp', 'MLP', 'A feed-forward network transforms each token on its own.', ['x', 'W₁', 'W₂']],
  ['residual-layernorm', 'Residuals & Layer Norm', 'Skip connections and normalization keep deep stacks stable.', ['x', '+', 'norm']],
  ['output', 'Output', 'The final vector is turned into probabilities over the vocabulary.', ['logits', 'softmax', 'next']],
  ['training', 'Training', 'The model learns by predicting the next token and adjusting its weights.', ['predict', 'loss', 'update']],
];

export function buildChapters(session: Session): Chapter[] {
  return [
    ...inputChapters(session),
    ...upcoming.map(([id, title, summary, words]) => ({ id, title, summary, scene: placeholderScene(title, words) })),
  ];
}

export const chapters: Chapter[] = buildChapters(getSession());
