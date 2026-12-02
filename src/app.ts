import { Scene } from './engine/scene';
import type { Chapter } from './chapters';
import { type Session, MAX_TEXT_LENGTH, getSession } from './session';

/** Which chapter is "current" given each section's top offset from the viewport. Pure for testing. */
export function activeChapterIndex(tops: number[], threshold: number): number {
  let idx = 0;
  tops.forEach((top, i) => {
    if (top <= threshold) idx = i;
  });
  return idx;
}

/** Fraction (0..1) of a section scrolled through, from its viewport rect. Pure for testing. */
export function sectionProgress(top: number, height: number, viewport: number): number {
  const span = height - viewport;
  if (span <= 0) return top <= 0 ? 1 : 0;
  return Math.min(1, Math.max(0, -top / span));
}

export function renderApp(root: HTMLElement, chapters: Chapter[], session: Session = getSession()): void {
  root.innerHTML = `
    <a class="skip-link" href="#chapters">Skip to chapters</a>
    <header class="site-header">
      <a class="brand" href="#top">LLM <span>Explained</span></a>
      <nav aria-label="Chapters"><ol class="nav-list"></ol></nav>
      <label class="scroll-toggle">
        <input type="checkbox" id="scroll-sync" /> Scroll drives animation
      </label>
      <div class="text-bar">
        <label for="sentence">Your sentence</label>
        <input id="sentence" type="text" maxlength="${MAX_TEXT_LENGTH}" autocomplete="off" spellcheck="false"
               placeholder="Type a sentence…" />
        <span class="text-hint" id="sentence-hint" aria-live="polite"></span>
      </div>
    </header>
    <main id="top">
      <section class="hero">
        <h1>How an LLM <span>Transformer</span> Works</h1>
        <p>A visual, animated walkthrough of tokens, embeddings, attention, and everything in between.</p>
      </section>
      <div id="chapters"></div>
    </main>`;

  const input = root.querySelector<HTMLInputElement>('#sentence')!;
  const hint = root.querySelector('#sentence-hint')!;
  input.value = session.current.text;
  const updateHint = () => {
    const { usingExample, trace } = session.current;
    hint.textContent = usingExample ? 'Empty: showing an example' : `${trace.tokens.length} tokens`;
  };
  input.addEventListener('input', () => session.setText(input.value));
  session.subscribe('text', () => {
    // Keep the box in step when the page changes the sentence (e.g. "Generate next token").
    if (input.value !== session.current.text) input.value = session.current.text;
    updateHint();
  });
  updateHint();

  const navList = root.querySelector('.nav-list')!;
  const container = root.querySelector('#chapters')!;
  const syncBox = root.querySelector<HTMLInputElement>('#scroll-sync')!;
  const scenes: Scene[] = [];
  const sections: HTMLElement[] = [];
  const links: HTMLAnchorElement[] = [];

  chapters.forEach((ch, i) => {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = `#${ch.id}`;
    a.textContent = ch.title;
    li.appendChild(a);
    navList.appendChild(li);
    links.push(a);

    const section = document.createElement('section');
    section.className = 'chapter';
    section.id = ch.id;
    section.setAttribute('aria-labelledby', `${ch.id}-h`);
    section.innerHTML = `<h2 id="${ch.id}-h"><span class="chapter-num">${i + 1}</span> ${ch.title}</h2><p class="chapter-summary">${ch.summary}</p>`;
    const scene = new Scene(ch.scene);
    section.appendChild(scene.root);
    if (ch.extra) section.appendChild(ch.extra());
    container.appendChild(section);
    scenes.push(scene);
    sections.push(section);
  });

  const onScroll = () => {
    const tops = sections.map((s) => s.getBoundingClientRect().top);
    const active = activeChapterIndex(tops, window.innerHeight * 0.4);
    links.forEach((a, i) => (i === active ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')));
    if (syncBox.checked) {
      const r = sections[active].getBoundingClientRect();
      scenes[active].setProgress(sectionProgress(r.top, r.height, window.innerHeight));
    }
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  syncBox.addEventListener('change', () => {
    root.classList.toggle('scroll-sync', syncBox.checked);
    onScroll();
  });
  onScroll();
}
