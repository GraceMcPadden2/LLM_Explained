import { clamp } from './easing';

export interface Step {
  /** Time (seconds) at which this step begins. */
  time: number;
  caption: string;
}

export interface TimelineState {
  time: number;
  duration: number;
  playing: boolean;
  stepIndex: number;
}

type Listener = (state: TimelineState) => void;

/**
 * Pure animation clock: no DOM, no requestAnimationFrame. The host calls
 * `tick(dtSeconds)` while playing. Steps are sorted time marks used for
 * step-forward/back and captions.
 */
export class Timeline {
  readonly duration: number;
  readonly steps: readonly Step[];
  private _time = 0;
  private _playing = false;
  private listeners = new Set<Listener>();

  constructor(duration: number, steps: Step[] = []) {
    if (!(duration > 0)) throw new Error('Timeline duration must be > 0');
    this.duration = duration;
    this.steps = [...steps].sort((a, b) => a.time - b.time);
  }

  get time(): number {
    return this._time;
  }
  get playing(): boolean {
    return this._playing;
  }
  get progress(): number {
    return this._time / this.duration;
  }
  get ended(): boolean {
    return this._time >= this.duration;
  }

  /** Index of the last step whose start time <= current time (-1 if none). */
  get stepIndex(): number {
    let idx = -1;
    for (let i = 0; i < this.steps.length; i++) {
      if (this.steps[i].time <= this._time + 1e-9) idx = i;
      else break;
    }
    return idx;
  }

  get state(): TimelineState {
    return { time: this._time, duration: this.duration, playing: this._playing, stepIndex: this.stepIndex };
  }

  /** End time of step `index`: the next step's start, or the timeline end. */
  stepEnd(index: number): number {
    return index + 1 < this.steps.length ? this.steps[index + 1].time : this.duration;
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  play(): void {
    if (this.ended) this._time = 0;
    this._playing = true;
    this.emit();
  }
  pause(): void {
    this._playing = false;
    this.emit();
  }
  toggle(): void {
    if (this._playing) this.pause();
    else this.play();
  }

  /** Seek to an absolute time. Pauses playback only if `pause` is true. */
  seek(time: number, pause = false): void {
    this._time = clamp(time, 0, this.duration);
    if (pause) this._playing = false;
    this.emit();
  }
  seekProgress(p: number, pause = false): void {
    this.seek(clamp(p) * this.duration, pause);
  }

  /** Advance by dt seconds (only while playing). Stops at the end. */
  tick(dt: number): void {
    if (!this._playing || dt <= 0) return;
    this._time = Math.min(this.duration, this._time + dt);
    if (this._time >= this.duration) this._playing = false;
    this.emit();
  }

  /** Jump to the next step start (or the end). Pauses playback. */
  stepForward(): void {
    const next = this.steps.find((s) => s.time > this._time + 1e-9);
    this.seek(next ? next.time : this.duration, true);
  }

  /** Jump to the current step's start, or the previous one if already there. */
  stepBack(): void {
    let target = 0;
    for (const s of this.steps) {
      if (s.time < this._time - 1e-9) target = s.time;
      else break;
    }
    this.seek(target, true);
  }

  reset(): void {
    this._time = 0;
    this._playing = false;
    this.emit();
  }

  private emit(): void {
    const s = this.state;
    this.listeners.forEach((fn) => fn(s));
  }
}
