import type { ChapterMeta } from './chapters/manifest';
import type { Session } from './session';

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** The pipeline in reading order. Chapter 5 (the block) labels the group; the others are stages. */
const BEFORE = ['tokenization', 'embeddings', 'positional-encoding'];
const IN_BLOCK = ['attention', 'multi-head', 'mlp', 'residual-layernorm'];
const AFTER = ['output'];

/**
 * Intro section: title, one-line pitch and an overview diagram of the whole pipeline.
 * Every stage is a real link to its chapter, so the diagram doubles as a table of contents.
 */
export function renderHero(metas: ChapterMeta[], session: Session): HTMLElement {
  const byId = new Map(metas.map((m, i) => [m.id, { ...m, num: i + 1 }]));
  const node = (id: string) => {
    const m = byId.get(id)!;
    return `<li class="pipeline-stage">
      <a href="#${m.id}" data-chapter="${m.id}" title="${esc(m.summary)}">
        <span class="pipeline-num" aria-hidden="true">${m.num}</span>
        <span class="pipeline-name">${esc(m.short)}</span>
        <span class="visually-hidden">Chapter ${m.num}: ${esc(m.title)}. ${esc(m.summary)}</span>
      </a></li>`;
  };
  const block = byId.get('transformer-block')!;
  const training = byId.get('training')!;

  const section = document.createElement('section');
  section.className = 'hero';
  section.setAttribute('aria-labelledby', 'hero-title');
  section.innerHTML = `
    <p class="eyebrow">An animated, interactive guide</p>
    <h1 id="hero-title">How an LLM <span>Transformer</span> Works</h1>
    <p class="hero-lead">Follow one sentence from raw text to a predicted next token: tokens, embeddings, attention and everything in between. Every number you see is computed live by a real, tiny transformer running in your browser.</p>
    <p class="hero-actions">
      <a class="button" href="#tokenization" data-chapter="tokenization">Start the story <span aria-hidden="true">→</span></a>
      <a class="button button-quiet" href="#output" data-chapter="output">Jump to predictions</a>
    </p>
    <figure class="pipeline">
      <figcaption>The whole pipeline at a glance. Select any stage to jump to its chapter.</figcaption>
      <ol class="pipeline-flow" aria-label="Transformer pipeline, in order">
        <li class="pipeline-io"><span class="pipeline-io-label">Your sentence</span><q id="hero-sentence"></q></li>
        ${BEFORE.map(node).join('')}
        <li class="pipeline-group">
          <a class="pipeline-group-title" href="#${block.id}" data-chapter="${block.id}">
            <span class="pipeline-num" aria-hidden="true">${block.num}</span> Transformer block <span class="pipeline-repeat">× N layers</span>
            <span class="visually-hidden">: ${esc(block.summary)}</span>
          </a>
          <ol class="pipeline-inner" aria-label="Inside one transformer block">${IN_BLOCK.map(node).join('')}</ol>
        </li>
        ${AFTER.map(node).join('')}
        <li class="pipeline-io pipeline-end"><span class="pipeline-io-label">Result</span><span>the next token</span></li>
      </ol>
      <p class="pipeline-training">
        <a href="#${training.id}" data-chapter="${training.id}"><span class="pipeline-num" aria-hidden="true">${training.num}</span> Training</a>
        <span>is how the weights behind every stage got their values.</span>
      </p>
    </figure>`;

  const sentence = section.querySelector('#hero-sentence')!;
  const show = () => (sentence.textContent = session.current.effectiveText);
  session.subscribe('text', show);
  show();
  return section;
}
