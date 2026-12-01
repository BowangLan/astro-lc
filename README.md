# Astro LC

A Bun and Turborepo workspace for an astronomical light-curve app.

| Workspace  | Stack                                                                          |
| ---------- | ------------------------------------------------------------------------------ |
| `apps/web` | Vite, React, TanStack Router and Query, Tailwind CSS v4, shadcn/ui             |
| `apps/api` | Python 3.12, uv, FastAPI, Uvicorn, Pydantic, Scalar, Lightkurve, NumPy, pandas |

## Run locally

Install Bun, Node.js 22.13 or newer, and uv. From the repo root:

```sh
bun install --frozen-lockfile
uv sync --locked --project apps/api
bun run dev
```

- Web app at `http://localhost:5180`.
- API at `http://127.0.0.1:8000`.
- Scalar reference at `http://127.0.0.1:8000/docs`. It reads the generated OpenAPI schema from `/openapi.json`.

Vite proxies `/api/search/*`, `/hello`, `/docs`, and `/openapi.json` to FastAPI in dev and preview. Set `API_PROXY_TARGET` when running Vite to use a different backend address. If you serve the built frontend yourself, forward those same paths to FastAPI on the frontend's origin.

## Documentation

- [Studio guide](docs/studio-guide.md): open observations, inspect charts and FITS files, and create apertures.
- [Technical overview](docs/architecture.md): archive API, FITS decoding, state ownership, and calculations.
- [Browser computation](docs/browser-computation.md): typed operations, implementation adapters, scientific data contracts, and worker lifecycle.
- [Layer operations](docs/layer-operations.md): supported light-curve operations, usage, parameters, behavior, and implementation references.
- [Lightkurve workflow parity](docs/lightkurve-parity.md): official workflows, cached real-data matrix, exact-array results, and reproduction commands.
- [Lightkurve parity closure](docs/lightkurve-parity-closure.md): exact algorithm results, root-cause fixes, and explicitly deferred frontend boundaries.
- [Parity evidence and maintenance](docs/lightkurve-evidence.md): current receipts, historical boundaries, and the [harness guide](scripts/lightkurve-parity/README.md).
- [Core algorithm benchmarks](scripts/astro-benchmark/README.md): cached real MAST inputs, native TypeScript/Lightkurve timing, exact output checks, and extensible implementation providers.
- [Agent instructions](AGENTS.md): repository conventions for coding agents.

## Frontend library organization

Place reusable processing algorithms, numerical helpers, and their input/output types in `apps/web/src/lib/<category>/<module>/`. For example, PLD correction belongs in `apps/web/src/lib/correctors/pldcorrector/`, with its implementation, numerical helpers, types, and upstream license together.

Use descriptive, domain-specific filenames such as `pldcorrector.ts`, `pld-numerics.ts`, and `pld-types.ts`. Avoid generic filenames such as `index.ts`, `utils.ts`, `helpers.ts`, `math.ts`, or `types.ts`. Import concrete modules directly rather than creating index/barrel entry points.

For code ported or adapted from an upstream library, link the original source files in the corresponding file headers using commit-pinned URLs, and preserve the upstream attribution and license.

Library modules must be independent of feature code: they must not import from `src/features`, React, or UI/state modules. Define the minimal data contracts in the library and adapt feature data at the integration boundary.

Keep components, hooks, application state, caches, and browser-worker orchestration in `apps/web/src/features/<feature>/`. Apply this structure to new or currently changed processing features; migrate unrelated existing code in a separate refactor.

## Commands

| Command                                      | Purpose                                              |
| -------------------------------------------- | ---------------------------------------------------- |
| `bun run dev`                                | Start both apps with reload                          |
| `bun run build`                              | Build the frontend into `apps/web/dist`              |
| `bun run check`                              | Run Oxlint, TypeScript, and Oxfmt checks             |
| `bun run format`                             | Format the workspace with Oxfmt                      |
| `bun run doctor`                             | Run React Doctor on the frontend                     |
| `bun test apps/web/tests`                    | Run frontend FITS and studio tests                   |
| `bun run parity:lightkurve`                  | Compare cached workflows exactly with Lightkurve     |
| `bun run benchmark:astro:prepare --download` | Cache real benchmark inputs and calibration          |
| `bun run benchmark:astro run`                | Benchmark TypeScript and native Lightkurve           |
| `bun run benchmark:astro:test`               | Check benchmark infrastructure and provider protocol |
| `VITE_REACT_SCAN=true bun run dev`           | Enable the React Scan overlay in development         |

Add frontend routes in `apps/web/src/routes`. The TanStack Router Vite plugin regenerates `apps/web/src/routeTree.gen.ts` when you start or build the app. To add shadcn components, run `bunx --bun shadcn@latest add <component> --cwd apps/web` from the repo root.

## Frontend copy

Use title case for page and section titles, buttons, tabs, and other short interface labels. Capitalize major words, preserve established abbreviations and product names, and keep explanatory sentences in sentence case. Apply the same wording to accessible names for controls.
