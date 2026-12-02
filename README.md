# LLM Explained

A simple website explaining how an LLM transformer works, with animations in the style of 3Blue1Brown. Built with Vite and plain TypeScript.

Live site: <https://gracemcpadden2.github.io/LLM_Explained/> (served from `/LLM_Explained/`; it goes live once GitHub Pages is enabled, see [Deployment](#deployment)).

| Intro and pipeline diagram | Attention chapter (deep link) |
| --- | --- |
| ![Intro with the pipeline overview diagram](docs/screenshots/home-desktop.png) | ![Attention chapter mid-animation](docs/screenshots/attention-desktop.png) |

| Output chapter | Phone: intro | Phone: chapter |
| --- | --- | --- |
| ![Output chapter with live next-token probabilities](docs/screenshots/output-desktop.png) | ![Intro on a phone](docs/screenshots/home-mobile.png) | ![A chapter on a phone](docs/screenshots/chapter-mobile.png) |

## Features

- **One guided story.** An intro with a pipeline diagram (every stage links to its chapter), then ten chapters from tokenization to training, all sharing one sentence and one real tiny transformer.
- **Shareable links.** The URL hash holds the chapter and your sentence: `#attention?t=Dogs%20chase%20cats`. It updates as you scroll and type; "Copy link" copies it. Back/Forward and hand-edited hashes work.
- **Fast first load.** Each chapter (code, CSS and scene) is a separate chunk, fetched only when its section nears the viewport or is deep-linked. The first paint loads just the page shell, the intro and the first chapter.
- **Responsive.** Two-column scenes collapse to one column, the pipeline diagram stacks vertically, and the header stops being sticky on phones.
- **Accessible.** Skip link, landmarks, labelled navigation, visible focus rings, keyboard-operable scenes (Space plays/pauses, arrow keys step), 44px touch targets, `prefers-reduced-motion` support, and theme colors that pass WCAG AA contrast (checked in `src/contrast.test.ts`).

## Project layout

- `src/app.ts`: page shell, lazy chapter mounting, scroll tracking, hash sync
- `src/hero.ts`: intro and pipeline diagram
- `src/route.ts`: `#chapter?t=sentence` parsing and formatting
- `src/chapters/manifest.ts`: chapter list and lazy loaders (add new chapters here)
- `src/engine/`: scene player, timeline and SVG helpers
- `src/transformer/`, `src/training/`, `src/sampling/`: the real tiny model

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

All colors, fonts, and spacing live as CSS variables in `src/theme.css`. Reuse those variables in new components instead of hard-coding values. If you change a color, `npm test` re-checks the contrast ratios.

## Deployment

`.github/workflows/deploy.yml` runs on every push and pull request:

- Pull requests: lint, test, build.
- Pushes to the default branch (`main`/`master`): the same, then deploy `dist/` to GitHub Pages.

One-time setup: in the repo's **Settings → Pages**, set **Source** to **GitHub Actions**. Until this is done the deploy job fails with `Creating Pages deployment failed: Not Found` and the live URL returns 404. After the first successful deploy, check that <https://gracemcpadden2.github.io/LLM_Explained/> loads with its assets and that a deep link such as `/LLM_Explained/#attention` opens the right chapter.

The Vite `base` is `/LLM_Explained/` (see `vite.config.ts`). If the repository is renamed, update it.

## License

Copyright (c) 2026 Grace McPadden. This project uses two licenses:

- **Code** (TypeScript, CSS, build and config files): [MIT License](LICENSE).
- **Educational content** (explanatory text, diagrams, animations, screenshots): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), full text in [LICENSE-CONTENT](LICENSE-CONTENT).

Both let you share and adapt the work, including commercially. For the content, give appropriate credit and indicate any changes; for the code, keep the copyright notice.
