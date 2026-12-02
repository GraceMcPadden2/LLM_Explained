import type { Session } from '../session';
import { divergingColor } from '../engine/svg';

const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const fmt = (x: number) => {
  const s = x.toFixed(2);
  return s === '-0.00' ? '0.00' : s;
};

/** Dark text on bright cells, light text on dark cells. */
function textOn(hex: string): string {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  return 0.299 * r + 0.587 * g + 0.114 * b > 140 ? '#0b0d12' : '#e8ebf2';
}

function vectorBlock(title: string, formula: string, values: number[], scale: number): string {
  const cells = values
    .map((v, i) => {
      const bg = divergingColor(v, scale);
      return `<li style="background:${bg};color:${textOn(bg)}" title="dimension ${i}: ${v}">${fmt(v)}</li>`;
    })
    .join('');
  return `<figure class="vec-block">
    <figcaption><strong>${title}</strong> <code>${formula}</code> <span class="vec-norm">‖·‖ = ${norm(values).toFixed(2)}</span></figcaption>
    <ol class="vec-cells" aria-label="${title}, ${values.length} values">${cells}</ol>
  </figure>`;
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

/** Panel showing the clicked token's id, embedding row, positional encoding and their sum. */
export function createTokenDetail(session: Session): HTMLElement {
  const root = document.createElement('section');
  root.className = 'token-detail';
  root.setAttribute('aria-label', 'Token detail');
  root.setAttribute('aria-live', 'polite');

  const render = () => {
    const { selected, trace } = session.current;
    if (selected === null) {
      root.innerHTML = `<p class="token-detail-hint">Click a token above to see its id, its embedding values, and the sum with its positional encoding.</p>`;
      return;
    }
    const piece = trace.tokens[selected];
    const id = trace.tokenIds[selected];
    const e = trace.tokenEmbeddings[selected];
    const pe = trace.positionalEncodings[selected];
    const sum = trace.embeddings[selected];
    root.innerHTML = `
      <header class="token-detail-head">
        <h3><code>${escapeHtml(piece)}</code></h3>
        <dl>
          <div><dt>Token id</dt><dd>${id}</dd></div>
          <div><dt>Position</dt><dd>${selected}</dd></div>
          <div><dt>Dimensions</dt><dd>${e.length}</dd></div>
        </dl>
        <button type="button" class="token-detail-close" aria-label="Close token detail">Close</button>
      </header>
      ${vectorBlock('Token embedding', `E[${id}]`, e, 2.5)}
      ${vectorBlock('Positional encoding', `PE[${selected}]`, pe, 1)}
      ${vectorBlock('Sum (input to layer 1)', `E[${id}] + PE[${selected}]`, sum, 2.5)}
      <p class="token-detail-note">Sinusoids stay within ±1, while embedding entries are on the order of 1, so position noticeably shifts every dimension. Red is negative, blue is positive.</p>`;
    root.querySelector('.token-detail-close')!.addEventListener('click', () => session.select(null));
  };

  render();
  session.subscribe('selection', render);
  session.subscribe('text', render);
  return root;
}
