# Browser astronomy computation

Astronomy computation runs locally in browser workers. There is no computation
server. The current implementations use TypeScript; the execution interface can
also host Lightkurve through a Python/WASM runtime or Rust/Go WASM adapters.
Rust WASM binning is implemented through the shared kernel package; TypeScript remains the default. See [shared scientific runtimes](shared-scientific-runtimes.md) for build commands, explicit selection, and remaining runtime work.

## Boundaries

- `lib/lightcurve/light-curve-data.ts` owns scientific curve contracts. `FluxInput`
  and `FoldedFlux` no longer belong to the period-search module.
- `lib/astro/engine/astro-engine-types.ts` defines typed operation requests,
  results, implementations, and execution provenance.
- `lib/astro/engine/astro-engine.ts` selects implementations, initializes them
  lazily, serializes jobs per implementation, and snapshots returned data.
- `lib/astro/engine/typescript-astro-engine.ts` adapts the existing numerical
  modules. Their public algorithm functions remain independently usable.
- `features/studio/computation/layer-computation.ts` maps layer settings into extraction
  and correction operations. `period-computation.ts` composes flattening and
  period search using independently selected implementations.
  `computation/default-light-curve.ts` applies default PLD after FITS decoding;
  pure curve validation and alignment remain in `model/studio-curve-adapter.ts`.
- `features/studio/workers/studio-astro-engine.ts` is the application composition
  root. FITS/default PLD, layer extraction, legacy PLD aperture extraction, and
  period-analysis workers construct their engines here.

The saved studio settings select scientific methods: for example,
`LightCurveLayer.config.method` and `PeriodAnalysisSettings.search.method`.
`AstroExecutionProvenance.implementationId` and `.implementationVersion` describe
the implementation that actually ran. These are separate concepts.

## Adding an operation

1. Implement the pure algorithm and its minimal input/output types in
   `apps/web/src/lib/<category>/<module>/` (no React or `src/features` imports;
   link commit-pinned upstream sources and preserve upstream licenses if ported).
2. Add the operation ID, request type, and result type to
   `AstroOperationRequests` and `AstroOperationResults` in
   `apps/web/src/lib/astro/engine/astro-engine-types.ts`.
3. Wire the default TypeScript handler in `createTypeScriptAstroImplementation()`
   in `apps/web/src/lib/astro/engine/typescript-astro-engine.ts` (and verify
   `AstroEngine` result snapshotting in `astro-engine.ts` covers any new
   container/typed-array shapes).
4. If the operation is exposed in the Studio UI, wire saved settings and
   constraints in `features/studio/model/`, execution orchestration in
   `features/studio/computation/` (`layer-computation.ts` or
   `period-computation.ts`), worker protocols/buffer transfers in
   `features/studio/workers/` if needed, and controls in
   `features/studio/components/`.
5. Add unit/engine tests under `apps/web/tests/` and, if benchmarking against
   Lightkurve or alternative runtimes, register the operation in
   `scripts/astro-benchmark/` (see `scripts/astro-benchmark/README.md`).

## Adding an implementation

Implement `AstroImplementation` with an ID, version, and one or more typed handlers
in `AstroImplementation.operations`. Supported operation IDs are:

- `photometry.sap`, `photometry.prf`
- `correctors.pld`, `correctors.sff`, `correctors.cbv`
- `lightcurve.flatten`, `lightcurve.fold`, `lightcurve.bin`
- `periodogram.bls`, `periodogram.lomb-scargle`

Use `AstroImplementation.initialize()` to load a module/runtime on first use and
`AstroImplementation.dispose()` to release it. Bind runtime objects inside the
adapter; no Python proxies, WASM handles, functions, or UI objects belong in
scientific results. A Lightkurve adapter should construct the appropriate Python
objects, call the upstream method, and translate its returned arrays and metadata.
A Rust or Go adapter should translate that language's WASM interface to the same
operation contracts. Neither requires React to understand the runtime.

Register the implementation and select it per operation at the composition root.
For example, to select an implementation for BLS after that handler passes its contract and browser checks:

```ts
return createTypeScriptAstroEngine([rustImplementation], {
  "periodogram.bls": rustImplementation.id,
});
```

Other operations continue using TypeScript. `engine.run(operation, request,
{ implementationId })` can override a default for a single call. Explicitly
selecting an unknown implementation or unsupported operation throws; it never
falls back silently. `engine.capabilities()` lists registered operations without
loading their runtimes. Dataset/calibration compatibility remains a separate
studio concern.

The default implementation's version identifies its adapter contract; upstream
source revisions remain in method-specific `result.diagnostics.reference`.
Version future adapters with the actual numerical implementation/runtime identity
needed to reproduce their outputs. Record resolved defaults, seeds, dependency
versions, and calibration identities when an adapter introduces them.

## Scientific arrays and presentation

`LightCurveData.time`, `.flux`, `.fluxError`, and `.sourceIndices` describe the
returned scientific samples. `.flux` and `.fluxError` preserve float32/float64
storage. `.sourceIndices[i]` identifies the source observation cadence associated
with output row `i`; it does **not** identify a raw FITS table row.
`FitsObservation.pixelFrames.cadenceRows` owns that different mapping.

`LightCurveData.timeMetadata.unit`, `.format`, `.scale`, and `.referenceBjd` carry
known time metadata. Unknown fields stay unspecified. `.fluxUnit` describes the
returned values rather than borrowing a display label from the input dataset.
Period-analysis input preparation explicitly converts time values to days.
`AstroPeriodogramResult.powerNormalization` and `.powerUnit` describe the power
values: matching a method name alone does not establish equivalent normalization.

`studio-curve-adapter.ts` validates one-to-one cadence mappings and creates the
chart-facing arrays aligned with `FitsObservation.time`. Missing samples become
NaN; scientific output arrays are retained unchanged. Invalid, duplicate, or
timestamp-inconsistent mappings fail explicitly. Binning/resampling needs a
different lineage and presentation contract, not fabricated source indices.

The layer worker's scientific output is `LayerWorkerResponse.curve`; its aligned
chart values are `.flux` and `.fluxError`. `LayerExtractionStore` retains both in
the ready `LayerCurveState`, along with `.execution` for each pipeline stage.
Default PLD processing similarly retains its scientific result in
`FluxSeries.processing.curve` and provenance in `.processing.execution`.

For SAP-to-SFF composition, the adapter orders every intermediate column by
observation cadence together, preserving scalar precision. The saved
`SffLayerConfig.breakindex` uses observation cadence coordinates; it is mapped to
the intermediate curve's row coordinates alongside the quality mask.

## Ownership and lifecycle

See [Studio layer and analysis invariants](studio-invariants.md) for the saved
focus / processed-sample / published-result contract, inductive protocol proofs,
and executable adversarial worker schedules.

Inputs are borrowed until `engine.run()` settles. Callers must not mutate them
while queued/running; implementations must not mutate them. Implementations may
return views of input arrays or resident runtime memory. Before the next job
starts, the engine snapshots all result arrays and plain data into owned output.
Workers can transfer those output buffers without detaching inputs or runtime
memory. This deliberately pays a copy cost at the interoperability boundary.

Jobs using one implementation are serialized. Independent implementations can
execute asynchronously without sharing a queue. Studio workers also serialize
multi-stage pipelines so later requests cannot interleave their stages.

`AstroRunOptions.signal` suppresses queued work and late results. It cannot
preempt an uncooperative synchronous TypeScript/WASM kernel. Implementations can
cooperate with the supplied signal; workers can be terminated for hard
cancellation. `engine.dispose()` rejects queued work, waits for active work, and
releases initialized runtimes once. Failed initialization remains failed for
that engine; recreate it to retry loading.

`PeriodAnalysisStore` reuses a worker after successful jobs. Superseding active
work, clearing the input, closing the store, or encountering an execution/runtime
error terminates it. Generation/job IDs reject stale and duplicate results.

Each extraction cache belongs to one dataset and one immutable engine
configuration. There is no runtime implementation-switching UI in this increment.
If that is added, replace/invalidate affected stores or include implementation
and version identity in cache keys; do not reuse entries solely by layer settings.

## Scope and validation

CBV and PRF adapters expose existing library implementations; the studio's
calibration availability constraints still apply. Lightweight chart folding
continues using the local pure TypeScript function; the engine also exposes the
typed fold operation for future worker integration. This is an execution boundary,
not a workflow editor or a dynamically generated settings UI.

Run `bun test apps/web/tests`, `bun run check`, and `bun run build`. Engine tests
cover selection, unsupported methods, lazy initialization, serialization, output
ownership, cancellation/disposal, and numerical adapter equality. Studio tests
exercise shortened/reordered output, metadata, quality masks, and SFF boundaries.
Worker tests exercise persistent jobs, transfers, cancellation, and preprocessing.

The historical Lightkurve parity reports remain captured reference runs. This
refactor does not refresh their pinned application-source hashes or claim new
native-runtime/WASM parity. New language/runtime implementations must validate
both algorithm results and adapter behavior against suitable scientific fixtures.

## Folded phase binning

`folded-flux.worker.ts` executes `computeFoldedFlux()` using `lightcurve.fold`
and optional `lightcurve.bin` engine operations. `useFoldedFlux()` cancels
superseded workers and hides stale results. The saved
`PeriodAnalysisSettings.customEpoch` overrides the candidate epoch;
`.binMinutes` selects equal-duration bins in phase, independently of chart width.

`BinnedLightCurve.time[i]` is the bin midpoint, `.flux[i]` is the finite-flux
mean, and `.fluxError[i]` is the RMS of finite input errors (population flux
scatter when no input error is finite). Empty bins have NaN flux and error.
`.counts[i]` counts member cadences; `.memberOffsets[i]` and
`.memberOffsets[i + 1]` delimit that bin's members in `.memberSourceIndices`.
There is no fabricated one-to-one cadence index for an averaged bin. The
folded chart exports counts, errors, and edges and displays uncertainty bars.

Post-flatten selection runs in `period-computation.ts`: inclusive excluded
time intervals precede iterative sigma clipping. `PeriodSearchOptions` saves
`.excludeTimeRanges` and `.outlierSigma`. These settings affect the shared
period-search and fold input. Display sampling never computes bin averages;
line decimation preserves extrema, while dense scatter uses deterministic
uniform reservoir samples within each screen column.
