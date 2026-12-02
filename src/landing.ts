export function renderLanding(root: HTMLElement): void {
  root.innerHTML = `
    <main>
      <h1>How an LLM <span>Transformer</span> Works</h1>
      <p>
        A visual, animated walkthrough of tokens, embeddings, attention, and
        everything in between.
      </p>
      <div class="status">Coming soon: the first animations</div>
    </main>
  `;
}
