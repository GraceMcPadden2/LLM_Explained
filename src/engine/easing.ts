export type Easing = (t: number) => number;

export const clamp = (v: number, min = 0, max = 1): number => Math.min(max, Math.max(min, v));
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

export const linear: Easing = (t) => t;
export const easeInOut: Easing = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
export const easeOut: Easing = (t) => 1 - Math.pow(1 - t, 3);

/** Normalised progress of `t` within [start, start + duration], clamped to 0..1. */
export function segment(t: number, start: number, duration: number, ease: Easing = easeInOut): number {
  if (duration <= 0) return t >= start ? 1 : 0;
  return ease(clamp((t - start) / duration));
}
