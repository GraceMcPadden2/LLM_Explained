import { formatHash } from '../route';
import { type Session, getSession } from '../session';

/** Jump to a chapter: update the hash (keeping the sentence, so Back works and the link stays shareable), scroll, and move focus to its heading. */
export function openChapter(id: string, session: Session = getSession()): void {
  const target = document.getElementById(id);
  if (!target) return;
  const hash = formatHash(id, session.current.text);
  if (location.hash !== hash) history.pushState(null, '', hash);
  // Smooth scrolling (and its reduced-motion opt-out) is handled in CSS.
  target.scrollIntoView?.();
  const heading = target.querySelector<HTMLElement>('h2');
  if (heading) {
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
}
