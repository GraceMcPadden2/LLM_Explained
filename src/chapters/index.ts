import type { SceneDefinition } from '../engine/scene';
import { type Session, getSession } from '../session';
import { createTokenDetail } from '../ui/tokenDetail';
import { embeddingsScene } from './embeddings';
import { placeholderScene } from './placeholder';
import { attentionScene } from './attention';
import { blockOverviewScene } from './blockOverview';
import { mlpScene } from './mlp';
import { multiHeadScene } from './multiHead';
import { positionalScene } from './positional';
import { residualScene } from './residual';
import { tokenizationScene } from './tokenization';
import { trainingChapter } from './training';

export interface Chapter {
  id: string;
  title: string;
  summary: string;
  scene: SceneDefinition;
  /** Optional interactive content rendered under the scene (e.g. a live demo). */
  extra?: () => HTMLElement;
}

/** Real scenes by chapter id; chapters without one still use the placeholder. */
const SCENES: Record<string, () => SceneDefinition> = {
  'transformer-block': blockOverviewScene,
  attention: attentionScene,
  'multi-head': multiHeadScene,
  mlp: mlpScene,
  'residual-layernorm': residualScene,
};

/** Chapters that run on the shared sentence. */
export function inputChapters(session: Session): Chapter[] {
  const extra = () => createTokenDetail(session);
  return [
    {
      id: 'tokenization',
      title: 'Tokenization',
      summary: 'Text is split into tokens, the units the model reads.',
      scene: tokenizationScene(session),
      extra,
    },
    {
      id: 'embeddings',
      title: 'Embeddings',
      summary: 'Each token ID becomes a vector that encodes meaning.',
      scene: embeddingsScene(session),
      extra,
    },
    {
      id: 'positional-encoding',
      title: 'Positional Encoding',
      summary: 'Position information is mixed in so word order matters.',
      scene: positionalScene(session),
      extra,
    },
  ];
}

const upcoming: [string, string, string, string[]][] = [
  ['attention', 'Attention', 'Tokens look at each other to decide what is relevant.', ['The', 'cat', 'sat']],
  ['transformer-block', 'The Transformer Block', 'Zoom out: one block is attention, an MLP, and the residual and normalization plumbing around them.', []],
  ['multi-head', 'Multi-Head Attention', 'Several attention heads capture different relationships in parallel.', []],
  ['mlp', 'MLP', 'A feed-forward network transforms each token on its own.', ['x', 'W₁', 'W₂']],
  ['residual-layernorm', 'Residuals & Layer Norm', 'Skip connections and normalization keep deep stacks stable.', ['x', '+', 'norm']],
  ['output', 'Output', 'The final vector is turned into probabilities over the vocabulary.', ['logits', 'softmax', 'next']],
];

export function buildChapters(session: Session): Chapter[] {
  return [
    ...inputChapters(session),
    ...upcoming.map(([id, title, summary, words]) => ({
      id,
      title,
      summary,
      scene: SCENES[id]?.() ?? placeholderScene(title, words),
    })),
    trainingChapter,
  ];
}

export const chapters: Chapter[] = buildChapters(getSession());
