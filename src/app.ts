import { Scene } from './engine/scene';
import type { Chapter } from './chapters';
import { type ChapterMeta, loadChapter } from './chapters/manifest';
import { renderHero } from './hero';
import { formatHash, parseHash } from './route';
import { openChapter } from './chapters/nav';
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

type Loader = (id: string, session: Session) => Promise<Chapter>;

/**
 * Build the page. Each chapter gets a light section shell right away; its code, scene
 * and interactive panels are loaded only when the section nears the viewport (or is
 * deep-linked), so the first paint stays small.
 */
export function renderApp(
  root: HTMLElement,
  metas: ChapterMeta[],
  session: Session = getSession(),
  load: Loader = loadChapter,
): void {
  root.innerHTML = `
    <a class="skip-link" href="#main">Skip to content</a>
    <header class="site-header">
      <a class="brand" href="#top" data-chapter="">LLM <span>Explained</span></a>
      <nav aria-label="Chapters"><ol class="nav-list"></ol></nav>
      <label class="scroll-toggle">
        <input type="checkbox" id="scroll-sync" /> Scroll drives animation
      </label>
      <div class="text-bar" id="text-bar">
        <label for="sentence">Your sentence</label>
        <input id="sentence" type="text" maxlength="${MAX_TEXT_LENGTH}" autocomplete="off" spellcheck="false"
               placeholder="Type a sentence…" aria-describedby="sentence-hint" />
        <span class="text-hint" id="sentence-hint" aria-live="polite"></span>
        <button type="button" class="copy-link" id="copy-link">Copy link</button>
        <span class="visually-hidden" id="copy-status" role="status"></span>
      </div>
    </header>
    <main id="main" tabindex="-1">
      <div id="top"></div>
      <div id="hero-slot"></div>
      <div id="chapters"></div>
      <section class="references" id="references" aria-labelledby="references-h">
        <h2 id="references-h">References</h2>
        <ol class="reference-list">
          <li>Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I.
            (2017). <cite>Attention Is All You Need.</cite>
            <a href="https://arxiv.org/abs/1706.03762" rel="noopener">arXiv:1706.03762</a>
            (<a href="https://arxiv.org/pdf/1706.03762" rel="noopener">PDF</a>)</li>
          <li>Serret, M. F. (2026). <cite>Understanding Transformers and Attention Mechanisms: An Introduction for Applied Mathematicians.</cite>
            <a href="https://arxiv.org/abs/2604.00965" rel="noopener">arXiv:2604.00965</a>
            (<a href="https://arxiv.org/pdf/2604.00965" rel="noopener">PDF</a>)</li>
        </ol>
      </section>
    </main>
    <footer class="site-footer">
      <p>LLM Explained: a tiny transformer, running live in your browser.
        <a href="#top" data-chapter="">Back to top</a></p>
      <p>Content licensed under
        <a href="https://creativecommons.org/licenses/by/4.0/" rel="license noopener">CC BY 4.0</a>;
        code under the
        <a href="https://github.com/GraceMcPadden2/LLM_Explained/blob/main/LICENSE" rel="noopener">MIT License</a>.</p>
    </footer>`;

  root.querySelector('#hero-slot')!.replaceWith(renderHero(metas, session));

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
    scheduleHash();
  });
  updateHint();

  const copyStatus = root.querySelector('#copy-status')!;
  root.querySelector<HTMLButtonElement>('#copy-link')!.addEventListener('click', async () => {
    writeHash(true);
    try {
      await navigator.clipboard.writeText(location.href);
      copyStatus.textContent = 'Link copied';
    } catch {
      copyStatus.textContent = 'Copy failed: the address bar now holds the link';
    }
  });

  // The header sentence bar stays collapsed while the full-screen landing is in view.
  const landing = root.querySelector<HTMLElement>('#landing')!;
  const textBar = root.querySelector('#text-bar')!;
  const updateLanding = () => {
    const inView = landing.getBoundingClientRect().bottom > window.innerHeight * 0.25;
    root.classList.toggle('landing-active', inView);
    textBar.toggleAttribute('inert', inView);
  };

  const navList = root.querySelector('.nav-list')!;
  const container = root.querySelector('#chapters')!;
  const syncBox = root.querySelector<HTMLInputElement>('#scroll-sync')!;
  const scenes: (Scene | undefined)[] = [];
  const sections: HTMLElement[] = [];
  const bodies: HTMLElement[] = [];
  const links: HTMLAnchorElement[] = [];
  const state: ('idle' | 'loading' | 'ready')[] = [];

  metas.forEach((ch, i) => {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = `#${ch.id}`;
    a.dataset.chapter = ch.id;
    a.textContent = ch.title;
    li.appendChild(a);
    navList.appendChild(li);
    links.push(a);

    const section = document.createElement('section');
    section.className = 'chapter';
    section.id = ch.id;
    section.setAttribute('aria-labelledby', `${ch.id}-h`);
    section.innerHTML = `<h2 id="${ch.id}-h"><span class="chapter-num">${i + 1}</span> ${ch.title}</h2>
      <p class="chapter-summary">${ch.summary}</p>
      <div class="chapter-body"></div>`;
    const body = section.querySelector<HTMLElement>('.chapter-body')!;
    body.innerHTML = '<p class="chapter-loading" role="status">Loading chapter…</p>';
    container.appendChild(section);
    sections.push(section);
    bodies.push(body);
    state.push('idle');
  });

  /** Fetch and mount one chapter (once). Resolves when it is on the page. */
  const mount = async (i: number): Promise<void> => {
    if (state[i] !== 'idle') return;
    state[i] = 'loading';
    const body = bodies[i];
    body.setAttribute('aria-busy', 'true');
    try {
      const ch = await load(metas[i].id, session);
      const scene = new Scene(ch.scene);
      const frag = document.createDocumentFragment();
      frag.appendChild(scene.root);
      if (ch.extra) frag.appendChild(ch.extra());
      body.replaceChildren(frag);
      scenes[i] = scene;
      state[i] = 'ready';
      // Chapters above a deep-linked one change the page height as they load: keep the target in place.
      realign();
      onScroll();
    } catch {
      state[i] = 'idle';
      body.innerHTML = '<p class="chapter-error" role="alert">This chapter failed to load. <button type="button" class="button button-quiet">Try again</button></p>';
      body.querySelector('button')!.addEventListener('click', () => void mount(i));
    } finally {
      body.removeAttribute('aria-busy');
    }
  };

  if (typeof IntersectionObserver === 'function') {
    const io = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          io.unobserve(e.target);
          void mount(sections.indexOf(e.target as HTMLElement));
        }),
      { rootMargin: '600px 0px' },
    );
    sections.forEach((s) => io.observe(s));
  } else {
    sections.forEach((_, i) => void mount(i));
  }

  // ---- Deep links -------------------------------------------------------
  let activeIndex = -1;
  /** While a deep link is settling, scrolling must not overwrite the URL. */
  let navigating = false;
  const releaseNavigation = () => {
    navigating = false;
  };
  ['wheel', 'touchstart', 'keydown', 'pointerdown'].forEach((ev) => window.addEventListener(ev, releaseNavigation, { passive: true }));

  const activeChapterId = () => (activeIndex >= 0 ? metas[activeIndex].id : '');
  const writeHash = (force = false) => {
    if (navigating && !force) return;
    const hash = formatHash(activeChapterId(), session.current.text);
    if (hash !== location.hash) history.replaceState(null, '', hash || location.pathname + location.search);
  };
  let hashTimer = 0;
  function scheduleHash(): void {
    window.clearTimeout(hashTimer);
    hashTimer = window.setTimeout(() => writeHash(), 250);
  }

  let navTarget = -1;
  const realign = () => {
    if (navigating && navTarget >= 0) sections[navTarget].scrollIntoView?.({ behavior: 'instant' });
  };

  /** Apply `#chapter?t=sentence`: set the sentence, load the chapter and bring it into view. */
  const applyRoute = (hash: string) => {
    const route = parseHash(hash);
    if (route.text !== null && route.text !== session.current.text) session.setText(route.text);
    const i = metas.findIndex((m) => m.id === route.chapter);
    if (i < 0) return;
    navigating = true;
    navTarget = i;
    sections[i].scrollIntoView?.();
    void mount(i).then(() => requestAnimationFrame(realign));
  };
  window.addEventListener('hashchange', () => applyRoute(location.hash));
  window.addEventListener('popstate', () => applyRoute(location.hash));

  // Chapter links (nav, hero diagram, footer) keep the sentence in the URL instead of dropping it.
  root.addEventListener('click', (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = (e.target as Element).closest<HTMLAnchorElement>('a[data-chapter]');
    if (!a) return;
    e.preventDefault();
    const id = a.dataset.chapter!;
    if (id === '') {
      history.pushState(null, '', formatHash('', session.current.text) || location.pathname + location.search);
      window.scrollTo({ top: 0 });
      root.querySelector<HTMLElement>('main')!.focus({ preventScroll: true });
    } else {
      openChapter(id, session);
    }
  });

  // ---- Scroll tracking --------------------------------------------------
  function onScroll(): void {
    const tops = sections.map((s) => s.getBoundingClientRect().top);
    const threshold = window.innerHeight * 0.4;
    const active = activeChapterIndex(tops, threshold);
    // Above the first chapter we are still in the intro.
    activeIndex = tops[0] > threshold ? -1 : active;
    links.forEach((a, i) => (i === activeIndex ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current')));
    if (activeIndex >= 0 && syncBox.checked) {
      const r = sections[activeIndex].getBoundingClientRect();
      scenes[activeIndex]?.setProgress(sectionProgress(r.top, r.height, window.innerHeight));
    }
    updateLanding();
    scheduleHash();
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  syncBox.addEventListener('change', () => {
    root.classList.toggle('scroll-sync', syncBox.checked);
    onScroll();
  });
  onScroll();

  if (location.hash) applyRoute(location.hash);
}
