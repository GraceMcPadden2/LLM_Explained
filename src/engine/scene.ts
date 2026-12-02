import { Timeline, type Step } from './timeline';
import { createCanvas } from './svg';

export interface SceneDefinition {
  title: string;
  /** Total length in seconds. */
  duration: number;
  /** Captioned beats; each is a stop for step forward/back. */
  steps: Step[];
  width?: number;
  height?: number;
  /** Build static SVG content once; return a pure `render(t)` used for every frame. */
  build(svg: SVGSVGElement, ctx: SceneContext): (time: number) => void;
}

/** Handed to `build` so scenes can add interactive controls, add their own DOM, and ask for a redraw when state changes. */
export interface SceneContext {
  /** Compact row in the stage's bottom bar, above the playback controls, for selectors, sliders, etc. */
  options: HTMLElement;
  /** Redraw the current frame after scene state (selected head, token…) changed. */
  requestRender(): void;
  /** Re-render the current frame (e.g. after the scene's data changed). */
  redraw(): void;
  /** Container below the full-screen stage, for scene-specific inputs and panels. */
  extra: HTMLElement;
}

export interface SceneOptions {
  /** Override reduced-motion detection (mainly for tests). */
  reducedMotion?: boolean;
}

let sceneSeq = 0;

/**
 * A Scene couples a SceneDefinition with a Timeline, an SVG canvas, a caption
 * panel and keyboard-accessible controls. Rendering is a pure function of time,
 * so play, scrub, step and scroll all share one code path.
 */
export class Scene {
  readonly timeline: Timeline;
  readonly root: HTMLElement;
  /** Overlay slot (top-left of the stage) for the title; a host may replace its content. */
  head!: HTMLElement;
  private render: (t: number) => void = () => {};
  private raf = 0;
  private lastFrame = 0;
  private reduced: boolean;
  private mq: MediaQueryList | null = null;

  private playBtn!: HTMLButtonElement;
  private slider!: HTMLInputElement;
  private timeLabel!: HTMLElement;
  private captionEl!: HTMLElement;
  private stepLabel!: HTMLElement;
  private controls!: HTMLElement;

  constructor(readonly def: SceneDefinition, opts: SceneOptions = {}) {
    this.timeline = new Timeline(def.duration, def.steps);
    this.root = document.createElement('div');
    this.root.className = 'scene';
    if (opts.reducedMotion !== undefined) {
      this.reduced = opts.reducedMotion;
    } else {
      this.mq = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : null;
      this.reduced = this.mq?.matches ?? false;
      this.mq?.addEventListener?.('change', (e) => this.setReducedMotion(e.matches));
    }
    this.buildDom();
    this.timeline.subscribe(() => this.sync());
    this.setReducedMotion(this.reduced);
  }

  get reducedMotion(): boolean {
    return this.reduced;
  }

  setReducedMotion(reduced: boolean): void {
    this.reduced = reduced;
    this.root.classList.toggle('reduced-motion', reduced);
    if (reduced) this.timeline.pause();
    this.playBtn.hidden = reduced;
    this.playBtn.disabled = reduced;
    this.sync();
  }

  /** Drive the scene from an external progress value (e.g. scroll), 0..1. */
  setProgress(p: number): void {
    this.timeline.seekProgress(p, true);
  }

  /** Time actually drawn: continuous normally, snapped to the end of the step when reduced. */
  get displayTime(): number {
    if (!this.reduced) return this.timeline.time;
    const i = this.timeline.stepIndex;
    return i < 0 ? 0 : this.timeline.stepEnd(i);
  }

  destroy(): void {
    cancelAnimationFrame(this.raf);
    this.timeline.pause();
  }

  private buildDom(): void {
    const id = `scene-${sceneSeq++}`;
    const { def } = this;
    this.root.innerHTML = `
      <div class="scene-stage">
        <div class="scene-view">
          <div class="scene-canvas" tabindex="0" role="group"
               aria-label="${escapeAttr(def.title)} animation. Space plays or pauses, arrow keys step."></div>
          <div class="scene-head"><p class="scene-title">${escapeHtml(def.title)}</p></div>
          <aside class="scene-caption" aria-labelledby="${id}-cap">
            <h3 id="${id}-cap" class="scene-step"></h3>
            <p class="scene-text" aria-live="polite"></p>
          </aside>
        </div>
        <div class="scene-dock">
          <div class="scene-options"></div>
          <div class="scene-controls" role="toolbar" aria-label="Animation controls">
            <button type="button" data-act="back" aria-label="Previous step">&#9664;&#9664;</button>
            <button type="button" data-act="play" aria-label="Play">&#9654;</button>
            <button type="button" data-act="forward" aria-label="Next step">&#9654;&#9654;</button>
            <input type="range" min="0" max="1000" value="0" step="1" aria-label="Scrub timeline" />
            <span class="scene-time" aria-hidden="true"></span>
          </div>
        </div>
      </div>
      <div class="scene-extra"></div>`;
    const q = <T extends HTMLElement>(s: string) => this.root.querySelector<T>(s)!;
    this.head = q('.scene-head');
    this.controls = q('.scene-controls');
    this.playBtn = q('[data-act=play]');
    this.slider = q('input[type=range]');
    this.timeLabel = q('.scene-time');
    this.captionEl = q('.scene-text');
    this.stepLabel = q('.scene-step');

    const canvas = q('.scene-canvas');
    const svg = createCanvas(def.width, def.height, def.title);
    canvas.appendChild(svg);
    const redraw = () => this.sync();
    this.render = def.build(svg, {
      options: q('.scene-options'),
      extra: q('.scene-extra'),
      requestRender: redraw,
      redraw,
    });

    this.playBtn.addEventListener('click', () => this.togglePlay());
    q('[data-act=back]').addEventListener('click', () => this.timeline.stepBack());
    q('[data-act=forward]').addEventListener('click', () => this.timeline.stepForward());
    this.slider.addEventListener('input', () => {
      this.timeline.seekProgress(Number(this.slider.value) / 1000, true);
    });
    canvas.addEventListener('keydown', (e) => {
      if (e.key === ' ' && !this.reduced) {
        e.preventDefault();
        this.togglePlay();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.timeline.stepForward();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.timeline.stepBack();
      }
    });
  }

  private togglePlay(): void {
    if (this.reduced) return;
    this.timeline.toggle();
    if (this.timeline.playing) {
      this.lastFrame = performance.now();
      this.raf = requestAnimationFrame(this.frame);
    }
  }

  private frame = (now: number): void => {
    if (!this.timeline.playing) return;
    this.timeline.tick((now - this.lastFrame) / 1000);
    this.lastFrame = now;
    if (this.timeline.playing) this.raf = requestAnimationFrame(this.frame);
  };

  private sync(): void {
    const tl = this.timeline;
    this.render(this.displayTime);
    const playing = tl.playing;
    this.playBtn.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
    this.playBtn.setAttribute('aria-label', playing ? 'Pause' : tl.ended ? 'Replay' : 'Play');
    this.slider.value = String(Math.round(tl.progress * 1000));
    this.slider.setAttribute('aria-valuetext', `${tl.time.toFixed(1)} of ${tl.duration.toFixed(1)} seconds`);
    this.timeLabel.textContent = `${tl.time.toFixed(1)}s / ${tl.duration.toFixed(1)}s`;
    const i = tl.stepIndex;
    this.stepLabel.textContent = i < 0 ? this.def.title : `Step ${i + 1} of ${tl.steps.length}`;
    this.captionEl.textContent = i < 0 ? '' : tl.steps[i].caption;
    this.controls.dataset.playing = String(playing);
  }
}

function escapeAttr(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
}
