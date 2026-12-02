# LLM Explained

A simple website explaining how an LLM transformer works, with animations in the style of 3Blue1Brown. Built with Vite and plain TypeScript.

Live site: `https://<owner>.github.io/LLM_Explained/`

## Local development

Requires Node 20+.

```sh
npm install
npm run dev      # dev server (served under /LLM_Explained/)
npm test         # Vitest
npm run lint     # ESLint
npm run build    # type-check + production build into dist/
npm run preview  # serve the production build locally
```

## Theme

All colors, fonts, and spacing live as CSS variables in `src/theme.css`. Reuse those variables in new components instead of hard-coding values.

## Deployment

`.github/workflows/deploy.yml` runs on every push and pull request:

- Pull requests: lint, test, build.
- Pushes to the default branch (`main`/`master`): the same, then deploy `dist/` to GitHub Pages.

One-time setup: in the repo's **Settings → Pages**, set **Source** to **GitHub Actions**.

The Vite `base` is `/LLM_Explained/` (see `vite.config.ts`). If the repository is renamed, update it.
