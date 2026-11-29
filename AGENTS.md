# Repository instructions

## Frontend library organization

- Put reusable processing algorithms, numerical helpers, and their input/output types in `apps/web/src/lib/<category>/<module>/`.
- Use `apps/web/src/lib/correctors/pldcorrector/` as the example: keep the correction implementation, numerical helpers, types, and upstream license together.
- Use descriptive, domain-specific filenames such as `pldcorrector.ts`, `pld-numerics.ts`, and `pld-types.ts`. Avoid generic filenames such as `index.ts`, `utils.ts`, `helpers.ts`, `math.ts`, or `types.ts`. Import concrete modules directly rather than creating index/barrel entry points.
- For code ported or adapted from an upstream library, include direct links to the original source files in the corresponding file headers, pinned to the reference commit. Preserve the upstream attribution and license.
- Library modules must not import from `src/features`, React, or UI/state modules. Define minimal library-owned data contracts and adapt feature data at the integration boundary.
- Keep components, hooks, application state, caches, and browser-worker orchestration in `apps/web/src/features/<feature>/`.
- Apply this rule to new or currently changed processing features. Leave unrelated existing code for a separate refactor.

## Communication

When explaining data, values, state, or mappings, name the exact field or property path that contains each value. Distinguish saved fields from derived fields and identify the source object or API response when relevant.
