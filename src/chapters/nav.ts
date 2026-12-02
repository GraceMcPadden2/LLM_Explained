/** Jump to a chapter's detailed view: update the hash (so Back works), scroll, and move focus to its heading. */
export function openChapter(id: string): void {
  const target = document.getElementById(id);
  if (!target) return;
  if (location.hash !== `#${id}`) history.pushState(null, '', `#${id}`);
  // Smooth scrolling (and its reduced-motion opt-out) is handled in CSS.
  target.scrollIntoView?.();
  const heading = target.querySelector<HTMLElement>('h2');
  if (heading) {
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
}
