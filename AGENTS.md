# Repository instructions

## Workspace map & key docs

- `apps/web/`: Vite + React Studio app. All scientific computation runs locally in browser Web Workers through `AstroEngine` (`docs/browser-computation.md`, `docs/architecture.md`, `docs/layer-operations.md`, `docs/studio-guide.md`).
- `apps/api/`: FastAPI proxy for MAST search, product download, and TESScut (`astro_api/main.py`, `search.py`, `download.py`, `tesscut.py`). No scientific light-curve computation runs on the server.
- `crates/`: Shared Rust kernels and WASM/PyO3 bindings; `packages/astro-wasm/` builds browser artifacts (`docs/shared-scientific-runtimes.md`).
- `scripts/astro-benchmark/`: Provider-neutral performance and scientific-output benchmark suite comparing TypeScript, native Lightkurve, and future WASM/Rust/Go providers (`scripts/astro-benchmark/README.md`).
- `scripts/lightkurve-parity/`: Pinned real-data Lightkurve parity harness and historical closure evidence (`scripts/lightkurve-parity/README.md`, `docs/lightkurve-parity-closure.md`, `docs/lightkurve-evidence.md`).

## Common workflows (where to start)

- **Add a new scientific operation (library + engine + Studio):** Start with `docs/browser-computation.md` ("Adding an operation") and `docs/layer-operations.md`.
- **Add or swap a computation runtime (Lightkurve/WASM/Rust/Go):** Start with `docs/browser-computation.md` ("Adding an implementation") for browser integration and `scripts/astro-benchmark/README.md` ("Add Rust, Go, WASM, or another implementation") for benchmarking.
- **Add or edit benchmark cases, operations, or datasets:** Start with `scripts/astro-benchmark/README.md` ("Add or edit benchmark cases", "Add a new benchmark operation", and "Add a new benchmark dataset").
- **Change archive search, FITS download, or TESScut endpoints:** Edit `apps/api/astro_api/` and `apps/api/tests/`.
- **Run or debug Lightkurve parity checks:** Start with `scripts/lightkurve-parity/README.md`.

- **Debug a data/chart mismatch in the real browser:** Start with `docs/browser-debugging.md`. Use the dev-only `?debug=1` inspector or the offline `?debug=pi-mensae` recipe, inspect `window.__ASTRO_DEBUG__` summaries/pages, and run `bun run test:browser`. Verify the actual chart and worker lineage; do not infer browser correctness from a standalone numerical replay.

## Verification commands

Run from the repository root:

- `bun run check` — Oxlint, TypeScript (`tsc --noEmit`), and `oxfmt --check`.
- `bun test apps/web/tests` — frontend FITS, numerical, `AstroEngine`, worker, and Studio tests.
- `bun run test:browser` — real Chromium FITS/worker/chart checks and debug artifacts (install the Playwright Chromium binary first; see `docs/browser-debugging.md`).
- `bun run build` — production frontend build.
- `bun run parity:lightkurve:test` — parity harness checks and fresh native-versus-Studio-worker Pi Mensae transit pipeline.
- `bun run benchmark:astro:test` — benchmark TypeScript, protocol, validation, and infrastructure tests.
- `bun run benchmark:astro:prepare` / `bun run benchmark:astro run` — offline manifest regeneration (add `--download` only for missing raw FITS/calibrations) and benchmark execution.
- `PYTHONPATH=apps/api uv run --locked --project apps/api python -m unittest discover -s apps/api/tests` — FastAPI backend tests.
- `python3 -m unittest discover -s scripts/lightkurve-parity -p test_triage.py` — parity triage tests.

## Frontend architecture & folder structure

### Top-level `apps/web/src/` layout

- `components/ui/`: Reusable design-system UI primitives.
- `hooks/`: App-wide, feature-agnostic React hooks shared across features (e.g. `use-mobile.ts`). Do not put feature-specific store/domain hooks here, and do not reimplement global hooks inside feature files.
- `lib/<category>/<module>/`: Reusable processing algorithms, numerical helpers, and their input/output types.
- `routes/`: Thin route wrappers delegating to feature entrypoints.
- `features/<feature>/`: Feature-owned UI, hooks, state, workers, and domain models.

### Feature folder organization (`apps/web/src/features/<feature>/`)

Use `apps/web/src/features/studio/` as the reference layout for non-trivial features:

- `<feature>-page.tsx` (at feature root): Top-level route entrypoint and workspace layout shell.
- `components/`: React UI components (panels, toolbars, dialogs, charts, presentational views).
- `hooks/`: Feature-scoped React hooks (store selectors, derived selector hooks, shared feature hooks).
- `state/`: Feature stores, React contexts, and providers.
- `computation/`: Feature-owned execution workflows composing library operations. Keep pure data adapters in `model/` and worker transport in `workers/`.
- `workers/`: Web Workers (`*.worker.ts`), worker message protocols, and worker loaders.
- `model/`: Pure feature domain models, FITS/data adapters, visibility/selection rules, validation, and formatting. Must not import React or UI components.

Small features with only a handful of files (e.g. `archive-search`) may stay flat until they grow across multiple layers; omit empty subdirectories.

### State & hook boundaries

- Keep shared feature state in context-scoped stores under `state/` (using `useSyncExternalStore` selectors rather than module-level singletons).
- Consume shared feature state via selector hooks in `hooks/` at feature-panel boundaries; keep reusable/leaf UI and chart components prop-driven.
- Isolate high-frequency updates (e.g. frame playback `cadenceIndex`) to the narrowest subscribing component boundaries so unrelated panels skip re-rendering.

### Frontend library organization (`apps/web/src/lib/`)

- Put reusable processing algorithms, numerical helpers, and their input/output types in `apps/web/src/lib/<category>/<module>/`.
- Use `apps/web/src/lib/correctors/pldcorrector/` as the example: keep the correction implementation, numerical helpers, types, and upstream license together.
- For code ported or adapted from an upstream library, include direct links to the original source files in the corresponding file headers, pinned to the reference commit. Preserve the upstream attribution and license.
- Library modules must not import from `src/features`, React, or UI/state modules. Define minimal library-owned data contracts and adapt feature data at the integration boundary.

### Naming & imports

- Use descriptive, domain-specific filenames such as `pldcorrector.ts`, `pld-numerics.ts`, `pld-types.ts`, `studio-store.ts`, and `use-studio-store.ts`. Avoid generic filenames such as `index.ts`, `utils.ts`, `helpers.ts`, `math.ts`, or `types.ts`. Import concrete modules directly rather than creating index/barrel entry points.
- Apply these rules to new or currently changed features. Leave unrelated existing code for a separate refactor.

## Communication

When explaining data, values, state, or mappings, name the exact field or property path that contains each value. Distinguish saved fields from derived fields and identify the source object or API response when relevant.
