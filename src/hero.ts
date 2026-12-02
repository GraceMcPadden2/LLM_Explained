import type { ChapterMeta } from './chapters/manifest';
import { DEFAULT_TEXT, MAX_TEXT_LENGTH, type Session } from './session';
import { openChapter } from './chapters/nav';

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
    <div class="landing" id="landing">
      <p class="eyebrow">An animated, interactive guide</p>
      <h1 id="hero-title">How an LLM <span>Transformer</span> Works</h1>
      <p class="hero-lead">Follow one sentence from raw text to a predicted next token. Every number you see is computed live by a real, tiny transformer running in your browser.</p>
      <form class="landing-form" id="landing-form" autocomplete="off">
        <label for="landing-sentence">Start with your own sentence</label>
        <input id="landing-sentence" class="landing-input" type="text" maxlength="${MAX_TEXT_LENGTH}" spellcheck="false"
               placeholder="${esc(DEFAULT_TEXT)}" aria-describedby="landing-hint" />
        <p class="landing-hint" id="landing-hint">Up to ${MAX_TEXT_LENGTH} characters. Leave it empty to use the example.</p>
        <div class="hero-actions">
          <button type="submit" class="button button-large">Begin <span aria-hidden="true">→</span></button>
          <button type="button" class="button button-quiet" id="landing-example">Use the example: “${esc(DEFAULT_TEXT)}”</button>
        </div>
      </form>
      <button type="button" class="landing-more" id="landing-more">See the pipeline <span aria-hidden="true">↓</span></button>
    </div>
    <div class="overview" id="overview" tabindex="-1">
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
    </figure>
    </div>`;

  const input = section.querySelector<HTMLInputElement>('#landing-sentence')!;
  input.value = session.current.text;
  const begin = (text: string) => {
    session.setText(text);
    input.value = session.current.text;
    openChapter('tokenization', session);
  };
  section.querySelector('#landing-form')!.addEventListener('submit', (e) => {
    e.preventDefault();
    begin(input.value);
  });
  section.querySelector('#landing-example')!.addEventListener('click', () => begin(DEFAULT_TEXT));
  section.querySelector('#landing-more')!.addEventListener('click', () => {
    const overview = section.querySelector<HTMLElement>('#overview')!;
    overview.scrollIntoView?.();
    overview.focus({ preventScroll: true });
  });
  // Keep the landing box in step when the sentence is edited elsewhere (header bar, generate).
  session.subscribe('text', () => {
    if (document.activeElement !== input) input.value = session.current.text;
  });

  const sentence = section.querySelector('#hero-sentence')!;
  const show = () => (sentence.textContent = session.current.effectiveText);
  session.subscribe('text', show);
  show();
  return section;
}
