import { beforeEach, describe, expect, it, vi } from 'vitest';
import { renderApp } from './app';
import { chapters } from './chapters';
import { chapterMeta } from './chapters/manifest';
import { DEFAULT_TEXT, MAX_TEXT_LENGTH, Session } from './session';

const fakeLoad = async (id: string) => chapters.find((c) => c.id === id)!;

describe('manifest', () => {
  it('matches the full chapter list in id, title and summary', () => {
    expect(chapterMeta.map((m) => [m.id, m.title, m.summary])).toEqual(chapters.map((c) => [c.id, c.title, c.summary]));
  });
});

describe('renderApp', () => {
  beforeEach(() => {
    document.body.innerHTML = '<div id="app"></div>';
    history.replaceState(null, '', '/');
  });
  const mount = (session = new Session()) => {
    const root = document.getElementById('app')!;
    renderApp(root, chapterMeta, session, fakeLoad);
    return root;
  };

  it('renders an intro whose diagram links to every chapter', () => {
    const root = mount();
    const hrefs = [...root.querySelectorAll<HTMLAnchorElement>('.pipeline a')].map((a) => a.getAttribute('href'));
    for (const m of chapterMeta) expect(hrefs).toContain(`#${m.id}`);
    expect(root.querySelectorAll('h1')).toHaveLength(1);
  });

  it('has landmarks, a skip link that targets main, and labelled navigation', () => {
    const root = mount();
    expect(root.querySelector('a.skip-link')!.getAttribute('href')).toBe('#main');
    expect(root.querySelector('main#main')).not.toBeNull();
    expect(root.querySelector('nav[aria-label="Chapters"]')).not.toBeNull();
    expect(root.querySelectorAll('section.chapter')).toHaveLength(chapterMeta.length);
  });

  it('starts chapters as light shells and mounts one on demand (no IntersectionObserver => all load)', async () => {
    const root = mount();
    await new Promise((r) => setTimeout(r, 0));
    expect(root.querySelectorAll('.scene').length).toBe(chapterMeta.length);
    expect(root.querySelector('.chapter-loading')).toBeNull();
  });

  it('applies the sentence from the URL hash and writes it back when typing', async () => {
    history.replaceState(null, '', '/#attention?t=Dogs+bark');
    const session = new Session();
    mount(session);
    expect(session.current.text).toBe('Dogs bark');
    expect(document.querySelector<HTMLInputElement>('#sentence')!.value).toBe('Dogs bark');
    window.dispatchEvent(new Event('keydown')); // the visitor takes over from the deep link
    session.setText('Birds sing');
    await vi.waitFor(() => expect(decodeURIComponent(location.hash)).toContain('t=Birds+sing'), { timeout: 3000 });
  });

  it('keeps the sentence when a chapter link is followed', () => {
    const session = new Session();
    const root = mount(session);
    session.setText('Hi there');
    root.querySelector<HTMLAnchorElement>('.nav-list a[data-chapter="mlp"]')!.click();
    expect(parseHashText(location.hash)).toBe('Hi there');
    expect(location.hash.startsWith('#mlp')).toBe(true);
  });

  it('renders a landing with a prefilled, length-limited input and a Begin button', () => {
    const root = mount();
    const input = root.querySelector<HTMLInputElement>('#landing-sentence')!;
    expect(input.value).toBe(DEFAULT_TEXT);
    expect(input.maxLength).toBe(MAX_TEXT_LENGTH);
    expect(root.querySelector('label[for="landing-sentence"]')).not.toBeNull();
    expect(root.querySelector('#landing-form button[type="submit"]')!.textContent).toContain('Begin');
  });

  it('submitting sets the sentence and scrolls to tokenization; empty falls back to the example', () => {
    const session = new Session();
    const root = mount(session);
    const scroll = vi.fn();
    document.getElementById('tokenization')!.scrollIntoView = scroll;
    const input = root.querySelector<HTMLInputElement>('#landing-sentence')!;
    const form = root.querySelector<HTMLFormElement>('#landing-form')!;
    input.value = 'Dogs bark';
    form.dispatchEvent(new Event('submit', { cancelable: true }));
    expect(session.current.text).toBe('Dogs bark');
    expect(scroll).toHaveBeenCalledTimes(1);
    expect(location.hash.startsWith('#tokenization')).toBe(true);
    input.value = '';
    form.dispatchEvent(new Event('submit', { cancelable: true }));
    expect(session.current.usingExample).toBe(true);
    expect(session.current.effectiveText).toBe(DEFAULT_TEXT);
    expect(scroll).toHaveBeenCalledTimes(2);
  });

  it('the example button submits the example sentence', () => {
    const session = new Session('something else');
    const root = mount(session);
    root.querySelector<HTMLButtonElement>('#landing-example')!.click();
    expect(session.current.text).toBe(DEFAULT_TEXT);
  });

  it('collapses the header text bar while the landing is in view', () => {
    const root = mount();
    const landing = root.querySelector<HTMLElement>('#landing')!;
    const bar = root.querySelector('#text-bar')!;
    landing.getBoundingClientRect = () => ({ bottom: 700 }) as DOMRect;
    window.dispatchEvent(new Event('scroll'));
    expect(root.classList.contains('landing-active')).toBe(true);
    expect(bar.hasAttribute('inert')).toBe(true);
    landing.getBoundingClientRect = () => ({ bottom: -10 }) as DOMRect;
    window.dispatchEvent(new Event('scroll'));
    expect(root.classList.contains('landing-active')).toBe(false);
    expect(bar.hasAttribute('inert')).toBe(false);
  });

  it('shows a retry when a chapter fails to load', async () => {
    const root = document.getElementById('app')!;
    renderApp(root, chapterMeta, new Session(), async () => {
      throw new Error('offline');
    });
    await new Promise((r) => setTimeout(r, 0));
    expect(root.querySelector('.chapter-error')).not.toBeNull();
  });
});

function parseHashText(h: string): string | null {
  return new URLSearchParams(h.slice(h.indexOf('?') + 1)).get('t');
}
