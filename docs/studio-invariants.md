# Studio layer and analysis invariants

The consistency boundary is a **subscriber notification** (Studio, extraction,
or analysis), and the end of each public action. It applies to every open dataset,
including inactive ones. A getter returns the last committed object and never
computes or publishes. `StudioDataset` fields are saved in session memory, not
persisted to FITS or across reloads. `DatasetLayerSnapshot`, processed samples,
and worker results are derived.

## Identity and availability

For dataset `d`, let `L = StudioStore.getLayerSnapshot(d.id)`,
`I = StudioStore.getAnalysisInput(d.id).curve`, and
`A = StudioStore.getAnalysisStore(d.id)`.

1. `StudioState.activeId` is null or names an open `StudioDataset.id`.
   `activateDataset()` ignores IDs that no longer exist. Dataset IDs are not
   reused during the store's lifetime, including after `dispose()`.
2. `d.activeLayerId === (L.activeLayer?.id ?? null)`.
   A nonnull `L.activeLayer` belongs to `L.layers` and has `.visible === true`.
   Null focus is equivalent to no visible committed layers. Availability is
   independent: a pending/unavailable layer remains focused; there is no silent
   substitution of another layer's samples.
3. `L.layers` contains imported `source:<name>`, selected `pixel:<index>`, and
   custom `aperture:<id>` definitions. `L.preview` is separate and can never
   supply analysis input. `L.visibleLayerCount` counts visible committed layers.
   Source names and custom IDs must be unique within a dataset (decoder/store
   contract). Origin prefixes keep their namespaces separate.
4. Focus is resolved from visible definitions: keep an existing visible focus,
   otherwise choose the first visible source, diagnostic pixel, or custom layer
   in definition order, or null. Comparison visibility alone never changes a
   still-visible focus. Showing another layer explicitly focuses it. Hiding or
   removing the focused layer triggers fallback.
5. `StudioState.selectedPixels` is transient and belongs only to
   `StudioState.activeId`. Switching datasets clears it, so the old dataset's
   saved pixel focus must fall back **during that switch**, not on its next
   activation. Custom layers and source overrides persist independently.
   `selectPixels()` accepts only integer indices within an existing
   `d.observation.pixelFrames` stamp. An observation-less dataset has null focus.

`d.hiddenLayers`, `d.outlierLayers`, and `d.layerOverrides` are policies, not
registries of existing layers: entries for deselected diagnostic pixels can
remain for later reuse. Definitions come from the observation, `d.layers`, and
the current pixel selection. Likewise `d.apertures` stores reusable masks;
removing a saved mask does not remove a layer's already-committed
`LightCurveLayer.config.customPixels` or source/pixel override configuration.

These rules are established by `StudioStore.setState()` for all datasets before
`LayerSnapshotCache.update()` resolves `DatasetLayerSnapshot.activeLayer`.
The cache itself does not repair invalid saved focus; it projects the store's
already-normalized input.

## Processed sample lineage

For `R = L.activeLayer.data` with `R.status === "ready"`, let
`P = R.processed.points` and `C = R.processed.curve`. For every output row `i`,
with `j = C.sourceIndices[i]`:

| Property                                                             | Invariant / source                                                                  |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `C.time.length`, `.flux.length`, `.sourceIndices.length`, `P.length` | Equal; `.fluxError.length` also equals them when present                            |
| `P[i].index`                                                         | Equals `j`; indices are unique and strictly increasing in observation cadence order |
| `P[i].time`, `C.time[i]`                                             | Both equal `d.observation.time[j]`, in the native observation unit                  |
| `P[i].flux`, `C.flux[i]`                                             | Both equal `R.raw.flux[j]`                                                          |
| `C.fluxError[i]`                                                     | Equals `R.raw.fluxError[j]` when errors exist; nonfinite errors remain nonfinite    |
| `C.fluxUnit`                                                         | Equals `L.activeLayer.unit`, including an explicitly returned null unit             |
| `I.flux`, `.fluxError`, `.sourceIndices`                             | The same array objects as the corresponding `C` columns                             |
| `I.time[i]`                                                          | `C.time[i]` times the recognized native-to-days conversion factor                   |
| `I.timeMetadata.unit`                                                | `"d"`; `.referenceBjd` comes from `d.observation.metadata.bjdRef`                   |

`readLayerCadences()` first applies `d.analysis.hideFlagged` and
`d.analysis.qualityBitmask` (default `0xffffffff`), omits nonfinite time/flux,
then optionally clips outliers selected by `d.outlierLayers`. Clipping only
removes rows. `processLayerFlux()` constructs both `P` and `C` from that one
ordered row list. Main-chart normalization derives display values without
modifying `C`; histogram input is `C.flux`. Zoom, chart filters, and drawing
decimation do not alter scientific input.

`j` indexes the observation, not the raw FITS table.
`d.observation.pixelFrames.cadenceRows[j]` supplies the separate FITS-row mapping.
Worker scientific extraction output is validated and aligned by
`validateObservationCadences()` / `alignCurveToObservation()`; omitted output
cadences become NaN in aligned `LayerCurveState.flux`, so they cannot become
retained layer samples. Reordered scientific output does not reorder only one
column. Invalid or duplicate cadence mappings fail instead of being fabricated.

`I` is null when there is no focused layer, its `.data.status` is pending or
unavailable, or its native time unit is unrecognized. In the last case,
`PreparedLayerInput.error` explains the conversion failure while the main chart
can still use native samples. Ready layer data can contain zero samples or a
constant signal; it does not imply a successful period search.

**Sample construction proof.** Induct on the loop index in
`readLayerCadences()`: appending the current observation index preserves strict
order, uniqueness, finite time/flux, and the quality predicate. Filtering that
list by an outlier rejection mask preserves those properties. Each typed-array
constructor in `processLayerFlux()` maps the _same_ list without changing its
length or order, establishing every row equality in the table.
`analysisFluxInput()` changes only time and its metadata. Flattening preserves
cadence lineage; post-flatten exclusion and clipping select each column with
the same row indices in `selectLightCurve()`.

## Invalidation, selection, and publication

`LayerSnapshotCache` reuses `LayerSnapshot.data` only when these dependencies
are unchanged: observation time and quality-array identities, extraction key,
resolved unit, extraction status and raw array identities (or unavailable
message), `hideFlagged`, `qualityBitmask`, and layer outlier policy. It memoizes
`PreparedLayerInput` by that data object. Rename, color/visibility metadata,
cadence playback, and unrelated extraction results preserve processed samples.
Each extraction cache is scoped to one observation and immutable engine
configuration. `layerConfigCacheKey(config)` alone is not a cross-dataset or
cross-runtime cache key.

For every live `A`,
`A.matches(I, (d.analysis ?? defaultPeriodAnalysis).search) === true`.
`StudioStore.analysisJobs.get(d.id)` tracks layer ID, data object, quality-policy
flag, and search-options identity. A changed tuple resets
`d.analysis.selectedIndex` and `d.analysis.customPeriod` and synchronously
requests the current input (null clears results). Quality-mask edits invalidate
through the data dependency. A fresh search-options object conservatively
invalidates even if its values happen to be equal.

Chart modes, `selectedIndex`, `customPeriod`, `customEpoch`, and `binMinutes`
alone do not run another period search. Candidate selection clears a previous
custom period unless the same action explicitly supplies another custom period.
Saved candidate and custom-period fields are not mutually exclusive: the fold
uses `customPeriod` when nonnull, otherwise the effective candidate's period.
`effectivePeriodIndex()` validates the saved index against the
current result; an invalid saved index falls back to `result.bestIndex`.
`customEpoch` and `binMinutes` are independent saved fold preferences and survive
input changes. `configureFoldedAnalysis()` is one atomic commit: it disables
layer clipping when applying post-flatten clipping, resets the old candidate
when processing changes, and retains the custom period **explicitly submitted
in that action**. Later input changes still clear that period normally.

`PeriodAnalysisStore` records the exact `FluxInput` and `PeriodSearchOptions`
objects for its request. Its publication rules are:

- A changed nonnull input/options request replaces ready/error output with
  pending immediately. Replacing active work terminates its worker; a completed
  idle worker may be reused.
- Only a response whose worker object equals `this.worker` and whose `data.id`
  equals the nonnull `this.activeId` can publish. Acceptance consumes that ID
  **before** notifying, so duplicate replies cannot publish twice.
- Clearing input or closing sets `.activeId` to null and releases the worker;
  retired callbacks cannot restore results. A current active runtime failure
  produces an error. A failure of a current idle runtime preserves its valid
  completed result but releases the runtime.
- An extraction response additionally must match the worker generation,
  active request ID, and extraction key. It publishes a cache entry only while
  the key is desired. A later request for the same configuration can use the
  same in-flight result; the cache depends on immutable observation/configuration,
  not on the number of UI edits. Old keys cannot satisfy a new configuration.

Thus `A.getSnapshot().status === "ready"` implies its `.result` originated from
the current `I` and search options. It does **not** imply
`.result.curve.flux === I.flux`: flattening transforms flux and the subsequent
time exclusion / sigma clipping can remove more samples. BLS/LS validation may
reject small, constant, or otherwise unusable inputs. The result's retained
`sourceIndices` preserve observation identity through those operations.

## Transactions, removal, and folding

`StudioStore` normalizes all saved dataset focuses, refreshes their snapshots,
then schedules all changed analysis inputs before notifying subscribers.
`PeriodAnalysisStore.deferNotifications()` holds notifications across these
updates, not the updates themselves. Nesting and idempotent release support
reentrant actions. When a subscriber switches or removes a dataset, its action
performs another complete commit; subsequent subscribers read that newer,
consistent state. No continuation writes fold settings to whichever dataset a
subscriber happens to activate.

Inactive extraction completion follows the same scheduling rule. It may start
analysis in that inactive dataset. Unrelated datasets retain their snapshot,
input, result, and selection identities. This intentionally trades a little
background work for a coherent per-dataset published contract.

Dataset removal unsubscribes extraction, deletes caches/jobs/store maps,
terminates workers, and closes the retained analysis store before exposing the
new state. Closing notifications are deferred until the remaining datasets are
committed. Getters for the removed ID return the shared empty snapshot/input
and null stores; retained analysis-store references remain idle. `dispose()`
clears saved and derived state before notifications and invalidates FITS loads
already in flight with `StudioStore.lifetime`. The object can be reused by
React StrictMode; new loads belong to its new lifetime.

`PeriodAnalysisWindows` builds a memoized `FoldedFluxRequest` from the _current_
ready result, effective candidate/custom period, epoch, and bin size.
`useFoldedFlux()` exposes output only when its stored `.request === request`.
Effect cleanup disables callbacks and terminates superseded workers. Even a
reply arriving between a new render and effect cleanup stays hidden by request
identity. Unbinned folds permute all columns together; binned folds instead use
`BinnedLightCurve.memberOffsets` / `.memberSourceIndices` for many-to-one lineage.
A bin midpoint is never presented as an original cadence index.

## Executable evidence and proof scope

Run from the repository root:

```sh
uv run scripts/studio-invariants/check.py
bun test apps/web/tests/studio-invariants.test.ts apps/web/tests/studio-layer-analysis.test.ts apps/web/tests/period-analysis-runtime.test.ts
bun test apps/web/tests
bun run check
bun run build
bun run test:browser
```

`scripts/studio-invariants/check.py` pins Z3 through a PEP 723 script dependency.
It checks initialization and inductive preservation for an arbitrary dataset
under commits, removal, success/error replies, duplicate/stale replies, and
runtime failures. Layer/input/settings tokens and generations are symbolic
unbounded integers; visibility is an arbitrary set. Every negated preservation
obligation must be **UNSAT**. Two mutated transitions modeling the original
inactive-focus and inactive-scheduling defects must instead have **SAT**
countermodels. There are 14 obligations, including extraction-cache provenance
and stale-fold suppression. There is no trace-depth bound in the inductive
obligations.

Induction gives the result for any finite event history: initialization satisfies
the invariant; each transition preserves it; therefore every reachable state
satisfies it. Multiple datasets compose by conjunction because a reply changes
only its owning store and a transaction commits every changed dataset before
observation. Fresh request generations distinguish A→B→A, even if the original
input object returns. The sample-construction proof above is a separate loop
induction, not a claim that Z3 verifies floating-point astronomy.

The symbolic model is an abstraction, **not a formal verification of TypeScript
or React**. Its refinement assumptions are explicit:

- Decoded observations, configs, search-option objects and scientific arrays
  are treated as immutable after publication; consumers do not mutate getters.
  `matches()` and cache invalidation use object identity. Arbitrary external
  mutation bypassing actions is outside the contract.
- Worker messages are associated with the request they answer, and numerical
  adapters obey their array/lineage contracts. The transport may reorder,
  duplicate, fail, or deliver obsolete replies, but does not forge current IDs
  carrying a different request's payload.
- JavaScript executes each synchronous commit without asynchronous worker
  interleaving. Native `postMessage()` callbacks are asynchronous. Subscribers
  can reenter actions; nested commits finish before they return.
- Counters have not exhausted JavaScript's exact integer range. The proof uses
  mathematical integers; literal infinite execution with JS `number` counters
  is not proved.
- This is safety, not liveness: terminating workers, browser suspension, or a
  kernel that never settles can prevent a ready result indefinitely.

Implementation refinement is exercised by real-store tests, not assumed to be
proved by the model. `studio-invariants.test.ts` runs **all 4,096 four-event
schedules** over a fixed eight-event alphabet (dataset switches, removal,
pixel selection, aperture edits, oldest/newest period replies, extraction
replies), plus **64 deterministic 100-event histories** over a larger alphabet
including quality/mask/search/fold/display edits, hiding/removing layers,
duplicate replies, and runtime failures. Invariants are checked at **every
subscriber notification**, including inactive and retained removed stores,
as well as after each action. Failure reports include the reproducible trace.
These finite tests do not exhaust arbitrary real application histories.

Minimal regressions in `studio-layer-analysis.test.ts` cover:

| Original counterexample                                                                                                      | Repair                                                                                      |
| ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Select `pixel:0` in A → open B: A saved `activeLayerId` remained `pixel:0` while A snapshot had null focus                   | Normalize focus for every dataset using its actual pixel scope                              |
| Start A custom extraction → open B → A reply: A snapshot became ready but its analysis still matched null input              | Schedule analysis on inactive extraction completion                                         |
| Apply fold settings in A → pending subscriber activates B: a second settings action wrote A's period/epoch/bin values into B | Commit fold settings and explicit custom-period retention in one dataset-scoped transaction |
| Select a pixel for an observation without pixel frames: saved pixel focus had no derived definition                          | Validate existence and bounds before selecting pixels                                       |
| Remove A → delayed `activateDataset(A.id)`: `StudioState.activeId` named no dataset                                          | Ignore stale activation IDs                                                                 |
| Start a FITS load → dispose → resolve load: discarded work recreated datasets and workers                                    | Invalidate pending loads by store lifetime                                                  |

`layer-snapshot.test.ts`, `period-analysis-runtime.test.ts`, worker/numerical tests,
and the real Chromium fixture checks complement this protocol evidence. Browser
checks verify actual FITS decoding → worker stages → folded chart and its lineage;
the synthetic scheduling fixtures make no scientific-accuracy claim.

### Validation on 2026-12-06

- Z3: all 14 obligations passed; both intentionally broken transitions produced
  countermodels.
- Focused layer, scheduling, runtime, and snapshot tests: 41 passed. These include
  the 4,096 schedules and 64 long histories.
- `bun run check`, `bun run build`, and `git diff --check`: passed.
- The full 613-case frontend run with a 30-second timeout passed 612 cases; the
  existing native K2 protected-transit parity case exceeded that limit. Rerunning
  its entire `pld-stable-parity.test.ts` file with `--timeout 60000` passed all four
  cases, including protected-transit. The default five-second limit also timed
  out several existing numerical fixtures; no numerical assertion failed.
- Chromium verification is **not a clean test pass**: the full run was
  interrupted after its first timeout, and the standalone fixture retry exceeded
  the 60-second test timeout too. Both attempts produced a real chart and a debug
  report with `status.state === "ready"` and native reference parity passing.
  The screenshot was inspected, but this does not turn timed-out tests into a
  passing browser suite. Reports, screenshots, and traces are under the ignored
  `artifacts/browser-debug/` directory.
