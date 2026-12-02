import type { SceneDefinition } from '../engine/scene';
import { type Tween, el, tweenValue } from '../engine/svg';
import type { Kind, Session, SessionState } from '../session';

export const COLORS = { text: '#e8ebf2', muted: '#9aa3b8', blue: '#58c4dd', yellow: '#ffd34d', surface: '#151922' };
export const MONO = 'ui-monospace, Menlo, monospace';

/** Called whenever selection may have changed so a scene can restyle its frames. */
type Refresher = () => void;

export interface LiveApi {
  session: Session;
  /** Register a restyle callback that runs on every selection change. */
  onSelectionChange(fn: Refresher): void;
  /** Register a restyle callback for another kind of session change (e.g. 'candidate'). */
  onChange(kind: Kind, fn: Refresher): void;
}

export interface LiveSceneSpec extends Omit<SceneDefinition, 'build'> {
  /** Draw the scene for the current session state; return a pure render(t). */
  buildFor(svg: SVGSVGElement, state: SessionState, api: LiveApi): (time: number) => void;
  /** Extra session changes that redraw the whole scene (the sentence always does). */
  rebuildOn?: Kind[];
}

/**
 * A scene whose content is derived from the shared session: it rebuilds when the
 * sentence changes (the timeline position is kept) and restyles on token selection.
 */
export function liveScene(session: Session, spec: LiveSceneSpec): SceneDefinition {
  const { buildFor, rebuildOn = [], ...def } = spec;
  return {
    ...def,
    build(svg, ctx) {
      let render: (t: number) => void = () => {};
      let refreshers: Refresher[] = [];
      let others: { kind: Kind; fn: Refresher }[] = [];
      const api: LiveApi = {
        session,
        onSelectionChange: (fn) => refreshers.push(fn),
        onChange: (kind, fn) => others.push({ kind, fn }),
      };
      const rebuild = () => {
        svg.replaceChildren();
        refreshers = [];
        others = [];
        render = buildFor(svg, session.current, api);
        refreshers.forEach((fn) => fn());
        others.forEach((o) => o.fn());
      };
      rebuild();
      const rebuildAndDraw = () => {
        rebuild();
        ctx.redraw();
      };
      session.subscribe('text', rebuildAndDraw);
      rebuildOn.forEach((kind) => session.subscribe(kind, rebuildAndDraw));
      session.subscribe('selection', () => refreshers.forEach((fn) => fn()));
      for (const kind of ['candidate'] as const) {
        if (!rebuildOn.includes(kind)) session.subscribe(kind, () => others.filter((o) => o.kind === kind).forEach((o) => o.fn()));
      }
      return (t) => render(t);
    },
  };
}

/**
 * Make a token's SVG elements clickable. The first element is the keyboard
 * target (button semantics); `restyle` is called with the selected state.
 */
export function bindSelect(
  api: LiveApi,
  index: number,
  label: string,
  els: SVGElement[],
  restyle: (selected: boolean) => void,
): void {
  const toggle = () => api.session.select(api.session.current.selected === index ? null : index);
  els.forEach((e, k) => {
    e.classList.add('selectable');
    e.addEventListener('click', toggle);
    if (k === 0) {
      e.setAttribute('role', 'button');
      e.setAttribute('tabindex', '0');
      e.setAttribute('aria-label', `Inspect token ${label}`);
      e.addEventListener('keydown', (ev) => {
        const key = (ev as KeyboardEvent).key;
        if (key === 'Enter' || key === ' ') {
          ev.preventDefault();
          ev.stopPropagation();
          toggle();
        }
      });
    }
  });
  api.onSelectionChange(() => {
    const on = api.session.current.selected === index;
    els[0].setAttribute('aria-pressed', String(on));
    restyle(on);
  });
}

/** Transparent, clickable rectangle that outlines in yellow when `selected`. */
export function selectFrame(parent: Element, x: number, y: number, w: number, h: number): SVGRectElement {
  return el('rect', { x, y, width: w, height: h, rx: 4, fill: 'transparent', stroke: 'none', 'stroke-width': 2, 'pointer-events': 'all' }, parent);
}

export function setFrame(frame: SVGRectElement, selected: boolean): void {
  frame.setAttribute('stroke', selected ? COLORS.yellow : 'none');
}

/** Truncate a token piece to fit a narrow column. */
export function shorten(piece: string, maxChars: number): string {
  const chars = [...piece];
  return chars.length <= maxChars ? piece : chars.slice(0, Math.max(1, maxChars - 1)).join('') + '…';
}

/** Wrap boxes of the given widths into centered rows no wider than `maxWidth`. Returns x offsets (left edge) and row index. */
export function wrapRows(widths: number[], maxWidth: number, gap: number, centerX: number): { x: number; row: number }[] {
  const rows: number[][] = [[]];
  let used = 0;
  widths.forEach((w, i) => {
    const need = (rows.at(-1)!.length ? gap : 0) + w;
    if (rows.at(-1)!.length && used + need > maxWidth) {
      rows.push([]);
      used = 0;
    }
    used += (rows.at(-1)!.length ? gap : 0) + w;
    rows.at(-1)!.push(i);
  });
  const out: { x: number; row: number }[] = new Array(widths.length);
  rows.forEach((idxs, r) => {
    const total = idxs.reduce((s, i) => s + widths[i], 0) + gap * (idxs.length - 1);
    let x = centerX - total / 2;
    for (const i of idxs) {
      out[i] = { x, row: r };
      x += widths[i] + gap;
    }
  });
  return out;
}

/** Fade an element in over [start, start+duration] (and keep it visible afterwards). */
export function fadeIn(start: number, duration: number, set: (o: number) => void): Tween {
  return tweenValue(start, duration, 0, 1, set);
}

/** Opacity setter for a bare SVG element. */
export function opacityOf(node: Element): (o: number) => void {
  return (o) => node.setAttribute('opacity', String(o));
}

let clipSeq = 0;
/** A clipPath containing one rect; returns the rect so it can be animated. Coordinates are local to the clipped element (use 0,0 for a translated group). */
export function clipRect(svg: SVGSVGElement, x: number, y: number, w: number, h: number): { id: string; rect: SVGRectElement } {
  const id = `clip-${clipSeq++}`;
  const defs = el('defs', {}, svg);
  const cp = el('clipPath', { id }, defs);
  const rect = el('rect', { x, y, width: w, height: h }, cp);
  return { id, rect };
}
