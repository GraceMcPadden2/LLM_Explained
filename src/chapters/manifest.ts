import type { Session } from '../session';
import type { Chapter } from './index';

/** Static chapter info: enough to draw the nav, the hero diagram and a section shell without loading any chapter code. */
export interface ChapterMeta {
  id: string;
  title: string;
  /** Short label for the hero diagram. */
  short: string;
  summary: string;
}

export const chapterMeta: ChapterMeta[] = [
  { id: 'tokenization', title: 'Tokenization', short: 'Tokens', summary: 'Text is split into tokens, the units the model reads.' },
  { id: 'embeddings', title: 'Embeddings', short: 'Embeddings', summary: 'Each token ID becomes a vector that encodes meaning.' },
  { id: 'positional-encoding', title: 'Positional Encoding', short: 'Position', summary: 'Position information is mixed in so word order matters.' },
  { id: 'attention', title: 'Attention', short: 'Attention', summary: 'Tokens look at each other to decide what is relevant.' },
  { id: 'transformer-block', title: 'The Transformer Block', short: 'The block', summary: 'Zoom out: one block is attention, an MLP, and the residual and normalization plumbing around them.' },
  { id: 'multi-head', title: 'Multi-Head Attention', short: 'Multi-head', summary: 'Several attention heads capture different relationships in parallel.' },
  { id: 'mlp', title: 'MLP', short: 'MLP', summary: 'A feed-forward network transforms each token on its own.' },
  { id: 'residual-layernorm', title: 'Residuals & Layer Norm', short: 'Residual + norm', summary: 'Skip connections and normalization keep deep stacks stable.' },
  { id: 'output', title: 'Output', short: 'Output', summary: 'The final vector is turned into probabilities over the vocabulary, and one token is sampled.' },
  { id: 'training', title: 'Training', short: 'Training', summary: 'The model learns by predicting the next token, measuring its mistake, and adjusting its weights.' },
];

/** What a chapter module gives back once loaded. */
type Loaded = Pick<Chapter, 'scene' | 'extra'>;
type Loader = (session: Session) => Promise<Loaded>;

const detail = async (session: Session): Promise<Chapter['extra']> => {
  const { createTokenDetail } = await import('../ui/tokenDetail');
  return () => createTokenDetail(session);
};

/** Each loader is a dynamic import, so a chapter's code (and CSS) is fetched only when it nears the viewport. */
const loaders: Record<string, Loader> = {
  tokenization: async (s) => ({ scene: (await import('./tokenization')).tokenizationScene(s), extra: await detail(s) }),
  embeddings: async (s) => ({ scene: (await import('./embeddings')).embeddingsScene(s), extra: await detail(s) }),
  'positional-encoding': async (s) => ({ scene: (await import('./positional')).positionalScene(s), extra: await detail(s) }),
  attention: async () => ({ scene: (await import('./attention')).attentionScene() }),
  'transformer-block': async () => ({ scene: (await import('./blockOverview')).blockOverviewScene() }),
  'multi-head': async () => ({ scene: (await import('./multiHead')).multiHeadScene() }),
  mlp: async () => ({ scene: (await import('./mlp')).mlpScene() }),
  'residual-layernorm': async () => ({ scene: (await import('./residual')).residualScene() }),
  output: async (s) => {
    const m = await import('./output');
    const c = m.outputChapter(s);
    return { scene: c.scene, extra: c.extra };
  },
  training: async () => {
    const c = (await import('./training')).trainingChapter;
    return { scene: c.scene, extra: c.extra };
  },
};

/** Load one chapter's code and build its scene. */
export async function loadChapter(id: string, session: Session): Promise<Chapter> {
  const meta = chapterMeta.find((m) => m.id === id);
  const loader = loaders[id];
  if (!meta || !loader) throw new Error(`Unknown chapter: ${id}`);
  const parts = await loader(session);
  return { id, title: meta.title, summary: meta.summary, ...parts };
}
