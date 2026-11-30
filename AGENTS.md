# Repository instructions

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
