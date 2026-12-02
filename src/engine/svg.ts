import { lerp, type Easing, easeInOut, clamp } from './easing';

const NS = 'http://www.w3.org/2000/svg';

export type Attrs = Record<string, string | number>;

export function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  parent?: Element,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  setAttrs(node, attrs);
  parent?.appendChild(node);
  return node;
}

export function setAttrs(node: Element, attrs: Attrs): void {
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
}

export function createCanvas(width = 800, height = 450, label = ''): SVGSVGElement {
  const svg = el('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', preserveAspectRatio: 'xMidYMid meet' });
  if (label) svg.setAttribute('aria-label', label);
  return svg;
}

/** Interpolate between two `#rrggbb` colors. */
export function mixColor(a: string, b: string, t: number): string {
  const pa = parseHex(a);
  const pb = parseHex(b);
  const out = pa.map((v, i) => Math.round(lerp(v, pb[i], clamp(t))));
  return `#${out.map((v) => v.toString(16).padStart(2, '0')).join('')}`;
}

function parseHex(hex: string): number[] {
  const h = hex.replace('#', '');
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}

const HEAT_LOW = '#151922';
const HEAT_HIGH = '#58c4dd';

/** Map a value in [min,max] to a heatmap color. */
export function heatColor(v: number, min = 0, max = 1): string {
  const t = max === min ? 0 : (v - min) / (max - min);
  return mixColor(HEAT_LOW, HEAT_HIGH, t);
}

const NEG = '#fc6255';

/** Diverging color for signed values: negative → red, zero → surface, positive → blue. */
export function divergingColor(v: number, absMax = 1): string {
  const t = absMax === 0 ? 0 : clamp(Math.abs(v) / absMax);
  return mixColor(HEAT_LOW, v < 0 ? NEG : HEAT_HIGH, t);
}

export interface Primitive {
  g: SVGGElement;
  /** Set opacity 0..1. */
  setOpacity(o: number): void;
  /** Move to (x, y). */
  moveTo(x: number, y: number): void;
}

function primitive(parent: Element, x: number, y: number): Primitive {
  const g = el('g', { transform: `translate(${x} ${y})` }, parent);
  return {
    g,
    setOpacity: (o) => g.setAttribute('opacity', String(clamp(o))),
    moveTo: (nx, ny) => g.setAttribute('transform', `translate(${nx} ${ny})`),
  };
}

export interface TokenOpts {
  x: number;
  y: number;
  text: string;
  color?: string;
  height?: number;
  /** Fixed width; defaults to a width that follows the text length. */
  width?: number;
  fontSize?: number;
}

/** Default pill width for a piece of text at a given height. */
export function tokenWidth(text: string, height = 32): number {
  return Math.max(height, text.length * 10 + 20);
}

/** A rounded "pill" holding token text. */
export function token(parent: Element, o: TokenOpts): Primitive & { width: number } {
  const h = o.height ?? 32;
  const width = o.width ?? tokenWidth(o.text, h);
  const p = primitive(parent, o.x, o.y);
  const color = o.color ?? '#58c4dd';
  el('rect', { width, height: h, rx: 6, fill: '#151922', stroke: color, 'stroke-width': 2 }, p.g);
  const t = el('text', {
    x: width / 2,
    y: h / 2,
    'text-anchor': 'middle',
    'dominant-baseline': 'central',
    fill: '#e8ebf2',
    'font-family': 'ui-monospace, Menlo, monospace',
    'font-size': o.fontSize ?? 14,
  }, p.g);
  t.textContent = o.text;
  return { ...p, width };
}

export interface VectorOpts {
  x: number;
  y: number;
  values: number[];
  cell?: number;
  min?: number;
  max?: number;
  vertical?: boolean;
  cellW?: number;
  cellH?: number;
  gap?: number;
  color?: (v: number) => string;
}

export interface Grid extends Primitive {
  setValues(values: number[][]): void;
}

/** Heatmap grid; `rows` is row-major. */
export interface MatrixOpts {
  x: number;
  y: number;
  rows: number[][];
  cell?: number;
  /** Non-square cells: override width / height separately. */
  cellW?: number;
  cellH?: number;
  /** Gap between cells in px (default 2). */
  gap?: number;
  min?: number;
  max?: number;
  /** Custom value → color mapping (e.g. `divergingColor`); overrides min/max. */
  color?: (v: number) => string;
}

export function matrix(parent: Element, o: MatrixOpts): Grid {
  const cell = o.cell ?? 24;
  const cw = o.cellW ?? cell;
  const ch = o.cellH ?? cell;
  const gap = o.gap ?? 2;
  const p = primitive(parent, o.x, o.y);
  const rects: SVGRectElement[][] = [];
  const min = o.min ?? 0;
  const max = o.max ?? 1;
  const colorOf = o.color ?? ((v: number) => heatColor(v, min, max));
  o.rows.forEach((row, r) => {
    rects[r] = row.map((v, c) =>
      el('rect', {
        x: c * cw, y: r * ch, width: cw - gap, height: ch - gap, rx: Math.min(3, (cw - gap) / 2), fill: colorOf(v),
      }, p.g),
    );
  });
  return {
    ...p,
    setValues(values) {
      values.forEach((row, r) => row.forEach((v, c) => rects[r]?.[c]?.setAttribute('fill', colorOf(v))));
    },
  };
}

/** A vector is a single-row (or column) heatmap grid. */
export function vector(parent: Element, o: VectorOpts): Grid {
  const rows = o.vertical ? o.values.map((v) => [v]) : [o.values];
  return matrix(parent, { x: o.x, y: o.y, rows, cell: o.cell, cellW: o.cellW, cellH: o.cellH, gap: o.gap, min: o.min, max: o.max, color: o.color });
}

export interface LabelOpts {
  x: number;
  y: number;
  text: string;
  size?: number;
  color?: string;
  anchor?: 'start' | 'middle' | 'end';
  mono?: boolean;
}

/** A text label in the scene's palette. Returns the element so scenes can update `textContent`. */
export function label(parent: Element, o: LabelOpts): SVGTextElement {
  const t = el('text', {
    x: o.x, y: o.y, 'text-anchor': o.anchor ?? 'start', fill: o.color ?? '#e8ebf2', 'font-size': o.size ?? 13,
    'font-family': o.mono ? 'ui-monospace, Menlo, monospace' : 'system-ui, sans-serif',
  }, parent);
  t.textContent = o.text;
  return t;
}

export interface ArrowOpts {
  from: [number, number];
  to: [number, number];
  color?: string;
  width?: number;
}

export interface Arrow {
  g: SVGGElement;
  /** Draw the arrow partway: 0 = nothing, 1 = full length. */
  setProgress(p: number): void;
  setOpacity(o: number): void;
}

let arrowSeq = 0;

export function arrow(parent: Element, o: ArrowOpts): Arrow {
  const color = o.color ?? '#ffd34d';
  const w = o.width ?? 3;
  const id = `arrowhead-${arrowSeq++}`;
  const g = el('g', {}, parent);
  const defs = el('defs', {}, g);
  const marker = el('marker', {
    id, markerWidth: 6, markerHeight: 6, refX: 5, refY: 3, orient: 'auto', markerUnits: 'strokeWidth',
  }, defs);
  el('path', { d: 'M0,0 L6,3 L0,6 z', fill: color }, marker);
  const line = el('line', {
    x1: o.from[0], y1: o.from[1], x2: o.from[0], y2: o.from[1],
    stroke: color, 'stroke-width': w, 'stroke-linecap': 'round', 'marker-end': `url(#${id})`,
  }, g);
  return {
    g,
    setProgress(p) {
      const t = clamp(p);
      line.setAttribute('x2', String(lerp(o.from[0], o.to[0], t)));
      line.setAttribute('y2', String(lerp(o.from[1], o.to[1], t)));
      line.setAttribute('opacity', t === 0 ? '0' : '1');
    },
    setOpacity: (op) => g.setAttribute('opacity', String(clamp(op))),
  };
}

export interface Tween {
  start: number;
  duration: number;
  ease?: Easing;
  apply: (p: number) => void;
}

/**
 * Tweened transitions: scenes describe tweens on the scene clock and call
 * `applyTweens(tweens, t)` on every frame. Because each tween is a pure function
 * of time, scrubbing backwards and forwards is always consistent.
 */
export function applyTweens(tweens: readonly Tween[], t: number): void {
  for (const tw of tweens) {
    const raw = tw.duration <= 0 ? (t >= tw.start ? 1 : 0) : clamp((t - tw.start) / tw.duration);
    tw.apply((tw.ease ?? easeInOut)(raw));
  }
}

/** Convenience: tween a numeric value between a and b. */
export function tweenValue(start: number, duration: number, a: number, b: number, set: (v: number) => void, ease?: Easing): Tween {
  return { start, duration, ease, apply: (p) => set(lerp(a, b, p)) };
}
