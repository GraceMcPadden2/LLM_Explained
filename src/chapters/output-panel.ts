import './output.css';
import type { Session } from '../session';
import { MAX_TEXT_LENGTH } from '../session';
import { type Candidate, TEMPERATURE_RANGE, TOP_P_RANGE, DEFAULT_SAMPLING, formatProbability } from '../sampling/sampling';

const LIST_SIZE = 12;
let panelSeq = 0;

export const escapeHtml = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const num = (x: number, d = 2) => {
  const s = x.toFixed(d);
  return s === `-${(0).toFixed(d)}` ? (0).toFixed(d) : s;
};

/** Worked arithmetic for one candidate: logit → /T → exp → normalize → renormalize. Pure; exported for tests. */
export function candidateSteps(session: Session, c: Candidate): string[] {
  const { distribution: d } = session.current;
  const { temperature: T } = d.settings;
  const zMax = d.maxScaled * T;
  const steps = [
    `Logit: z = h · E[${c.id}] × ${num(session.model.config.logitScale / Math.sqrt(session.model.config.dModel), 3)} = ${num(c.logit, 3)}`,
    `Temperature: z / T = ${num(c.logit, 3)} / ${num(T)} = ${num(c.scaled, 3)}`,
    `Exponentiate: e^((z − z_max) / T) = e^((${num(c.logit, 3)} − ${num(zMax, 3)}) / ${num(T)}) = ${c.shiftedExp.toPrecision(3)} (subtracting z_max, the largest logit, keeps numbers small and does not change the result)`,
    `Softmax: p = ${c.shiftedExp.toPrecision(3)} / ${d.normalizer.toPrecision(4)} (the sum over all ${d.candidates.length} eligible tokens) = ${(c.baseProbability * 100).toFixed(2)}%`,
  ];
  if (c.kept) {
    steps.push(
      d.keptCount < d.candidates.length
        ? `Kept (rank ${c.rank + 1} of ${d.keptCount}). Renormalize over the kept tokens: ${(c.baseProbability * 100).toFixed(2)}% / ${(d.keptMass * 100).toFixed(2)}% = ${(c.probability * 100).toFixed(2)}%`
        : `Kept: nothing was cut, so the final probability is ${(c.probability * 100).toFixed(2)}%`,
    );
  } else {
    steps.push(
      c.cutBy === 'top-k'
        ? `Cut by top-k: it ranks ${c.rank + 1}, outside the top ${d.settings.topK}. Its sampling probability is 0%.`
        : `Cut by top-p: the more likely tokens already add up to at least ${num(d.settings.topP)}. Its sampling probability is 0%.`,
    );
  }
  return steps;
}

/** Controls, candidate list, worked example and the "generate next token" button. */
export function mountOutputPanel(session: Session): HTMLElement {
  const id = `out-${panelSeq++}`;
  const root = document.createElement('div');
  root.className = 'output-panel';
  const { temperature, topK, topP } = session.current.sampling;
  const vocab = session.model.tokenizer.vocab.length;
  root.innerHTML = `
    <h3 class="output-title">Try it: predict the next token</h3>
    <p class="output-intro">Edit the sentence at the top of the page, or tune the sampling below. Everything here comes from the real model run on your sentence.</p>
    <p class="output-context" id="${id}-ctx"></p>
    <form class="output-form" onsubmit="return false">
      <label for="${id}-t">Temperature <output id="${id}-tv"></output></label>
      <input id="${id}-t" type="range" min="${TEMPERATURE_RANGE.min}" max="${TEMPERATURE_RANGE.max}" step="${TEMPERATURE_RANGE.step}" value="${temperature}" />
      <label for="${id}-k">Top-k <output id="${id}-kv"></output></label>
      <input id="${id}-k" type="range" min="1" max="${Math.min(vocab, 60)}" step="1" value="${topK}" />
      <label for="${id}-p">Top-p <output id="${id}-pv"></output></label>
      <input id="${id}-p" type="range" min="${TOP_P_RANGE.min}" max="${TOP_P_RANGE.max}" step="${TOP_P_RANGE.step}" value="${topP}" />
      <div class="output-buttons">
        <button type="button" data-act="generate">Generate next token</button>
        <button type="button" data-act="reset">Reset sampling</button>
      </div>
    </form>
    <p class="output-status" role="status" aria-live="polite"></p>
    <h4 class="output-list-title" id="${id}-lt"></h4>
    <ol class="output-bars" aria-labelledby="${id}-lt"></ol>
    <section class="output-detail" aria-label="Candidate detail" aria-live="polite"></section>
    <p class="output-note"><strong>Heads up:</strong> this model’s weights are illustrative. They are random (seeded for reproducibility), not trained to convergence, so the predictions are not meaningful language and the “most likely” token is rarely sensible. The mechanics — unembedding, temperature, softmax, top-k, top-p, sampling — are exactly what a real model does. <code>&lt;unk&gt;</code> and whitespace-only tokens are masked because they cannot be written back as text.</p>`;

  const q = <T extends HTMLElement>(s: string) => root.querySelector<T>(s)!;
  const tIn = q<HTMLInputElement>(`#${id}-t`);
  const kIn = q<HTMLInputElement>(`#${id}-k`);
  const pIn = q<HTMLInputElement>(`#${id}-p`);
  const list = q('.output-bars');
  const detail = q('.output-detail');
  const status = q('.output-status');
  const genBtn = q<HTMLButtonElement>('[data-act=generate]');

  tIn.addEventListener('input', () => session.setSampling({ temperature: Number(tIn.value) }));
  kIn.addEventListener('input', () => session.setSampling({ topK: Number(kIn.value) }));
  pIn.addEventListener('input', () => session.setSampling({ topP: Number(pIn.value) }));
  q('[data-act=reset]').addEventListener('click', () => session.setSampling(DEFAULT_SAMPLING));
  genBtn.addEventListener('click', () => session.generate());

  const renderControls = () => {
    const { sampling } = session.current;
    tIn.value = String(sampling.temperature);
    kIn.value = String(sampling.topK);
    pIn.value = String(sampling.topP);
    q(`#${id}-tv`).textContent = num(sampling.temperature);
    q(`#${id}-kv`).textContent = String(sampling.topK);
    q(`#${id}-pv`).textContent = sampling.topP >= 1 ? '1.00 (off)' : num(sampling.topP);
    tIn.setAttribute('aria-valuetext', `${num(sampling.temperature)}`);
  };

  const renderList = () => {
    const { distribution: d, candidate, trace } = session.current;
    const rows = d.candidates.slice(0, LIST_SIZE);
    const max = Math.max(...rows.map((c) => Math.max(c.probability, c.baseProbability)));
    q(`#${id}-lt`).textContent = `Next-token probabilities after “…${trace.tokens.slice(-3).join('').replaceAll('▁', ' ').trim()}”: ${d.keptCount} of ${d.candidates.length} tokens kept`;
    list.innerHTML = rows
      .map((c) => {
        const shown = c.kept ? c.probability : c.baseProbability;
        const cls = ['output-row', c.kept ? '' : 'is-cut', candidate === c.id ? 'is-selected' : ''].filter(Boolean).join(' ');
        return `<li><button type="button" class="${cls}" data-id="${c.id}" aria-pressed="${candidate === c.id}">
          <code class="output-tok">${escapeHtml(c.token)}</code>
          <span class="output-bar"><span style="width:${((shown / max) * 100).toFixed(1)}%"></span></span>
          <span class="output-pct">${c.kept ? formatProbability(c.probability) : `cut (${c.cutBy})`}</span>
        </button></li>`;
      })
      .join('');
    list.querySelectorAll<HTMLButtonElement>('button').forEach((b) =>
      b.addEventListener('click', () => session.selectCandidate(Number(b.dataset.id))),
    );
  };

  const renderDetail = () => {
    const { candidate, distribution: d } = session.current;
    const c = candidate === null ? null : d.candidates.find((x) => x.id === candidate);
    if (!c) {
      detail.innerHTML = `<p class="output-hint">Click a candidate above, or a row in the animation, to see its logit and how its probability is computed.</p>`;
      return;
    }
    detail.innerHTML = `
      <header class="output-detail-head">
        <h4><code>${escapeHtml(c.token)}</code></h4>
        <dl>
          <div><dt>Token id</dt><dd>${c.id}</dd></div>
          <div><dt>Logit</dt><dd>${num(c.logit, 3)}</dd></div>
          <div><dt>Probability</dt><dd>${formatProbability(c.probability)}</dd></div>
        </dl>
        <button type="button" class="output-detail-close" aria-label="Close candidate detail">Close</button>
      </header>
      <ol class="output-steps">${candidateSteps(session, c).map((s) => `<li>${escapeHtml(s)}</li>`).join('')}</ol>`;
    detail.querySelector('.output-detail-close')!.addEventListener('click', () => session.selectCandidate(null));
  };

  const renderContext = () => {
    const { effectiveText, usingExample, generated } = session.current;
    const tail = effectiveText.length > 40 ? `…${effectiveText.slice(-40)}` : effectiveText;
    q(`#${id}-ctx`).innerHTML = `Context: <q>${escapeHtml(tail)}</q>${usingExample ? ' (example, your sentence is empty)' : ''}`;
    status.textContent = generated
      ? `Added “${generated.piece.replaceAll('▁', ' ').trim() || generated.piece}” (it had a ${formatProbability(generated.probability)} chance). ${generated.trimmed ? `The oldest words were dropped to stay within ${MAX_TEXT_LENGTH} characters. ` : ''}The page has updated.`
      : '';
  };

  const renderAll = () => {
    renderControls();
    renderContext();
    renderList();
    renderDetail();
  };
  renderAll();
  session.subscribe('text', renderAll);
  session.subscribe('sampling', () => {
    renderControls();
    renderList();
    renderDetail();
  });
  session.subscribe('candidate', () => {
    renderList();
    renderDetail();
  });
  return root;
}
