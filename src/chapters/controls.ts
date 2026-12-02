/** Small accessible selectors shared by the block-level chapters. */

export interface ChoiceOption {
  label: string;
  title?: string;
}

/**
 * A labelled group of toggle buttons (one pressed at a time). Arrow keys move
 * between options. Returns `set` so scenes can change the selection from code.
 */
export function choiceGroup(
  host: HTMLElement,
  legend: string,
  options: ChoiceOption[],
  initial: number,
  onChange: (index: number) => void,
): { set(index: number): void } {
  const wrap = document.createElement('div');
  wrap.className = 'choice-group';
  wrap.setAttribute('role', 'group');
  wrap.setAttribute('aria-label', legend);
  const span = document.createElement('span');
  span.className = 'choice-legend';
  span.setAttribute('aria-hidden', 'true');
  span.textContent = legend;
  wrap.appendChild(span);

  const buttons = options.map((opt, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = opt.label;
    if (opt.title) b.title = opt.title;
    b.addEventListener('click', () => set(i, true));
    b.addEventListener('keydown', (e) => {
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      const n = (i + d + options.length) % options.length;
      set(n, true);
      buttons[n].focus();
    });
    wrap.appendChild(b);
    return b;
  });

  function set(i: number, notify = false): void {
    buttons.forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
    if (notify) onChange(i);
  }
  set(initial);
  host.appendChild(wrap);
  return { set: (i) => set(i, true) };
}

/** A labelled range slider that reports integer values. */
export function sliderControl(
  host: HTMLElement,
  legend: string,
  min: number,
  max: number,
  initial: number,
  onChange: (value: number) => void,
): HTMLInputElement {
  const wrap = document.createElement('label');
  wrap.className = 'choice-group slider-control';
  const span = document.createElement('span');
  span.className = 'choice-legend';
  const input = document.createElement('input');
  input.type = 'range';
  input.min = String(min);
  input.max = String(max);
  input.step = '1';
  input.value = String(initial);
  const show = () => (span.textContent = `${legend} ${input.value}`);
  input.addEventListener('input', () => {
    show();
    onChange(Number(input.value));
  });
  show();
  wrap.append(span, input);
  host.appendChild(wrap);
  return input;
}
