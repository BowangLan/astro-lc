# Technical overview

Astro LC has a React/Vite frontend in `apps/web` and a FastAPI backend in `apps/api`. The backend searches MAST and downloads archive products; FITS decoding, charting, and Pixel Level Decorrelation (PLD) extraction run in the browser. Lightkurve is a backend dependency for archive searches and an offline numerical test reference; the frontend implements PLD in TypeScript. Setup and commands are in the [README](../README.md); user interactions are in the [studio guide](studio-guide.md).

## Archive search and download

| Endpoint                             | Implementation                                                                                                |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `POST /api/search/lightcurve`        | Lightkurve `search_lightcurve`                                                                                |
| `POST /api/search/target-pixel-file` | Lightkurve `search_targetpixelfile`                                                                           |
| `POST /api/search/tesscut`           | Direct MAST CAOM positional search                                                                            |
| `POST /api/search/download`          | Re-runs the search, matches the requested product, and serves the original FITS file or generated TESS cutout |

A search request's `target` accepts a name, catalog ID, coordinate string, or `{ "ra": ..., "dec": ... }` in ICRS degrees. Product searches accept `radius` in arcseconds or as `{ "value": ..., "unit": ... }`, plus the filters exposed in the guide. The API response's `results[]` holds product metadata; `results[].row_index` is the zero-based position in that response and `results[].download_id` identifies the product for download. Missing metadata is returned as `null`.

The download request's `method`, `search`, and `download_id` identify the result. TESS cutouts additionally accept `cutout_size` as a square side or `[height, width]`. The server rechecks the result rather than treating `row_index` as a durable identifier, downloads to a temporary directory, and removes the temporary files after serving the response. `/docs` and `/openapi.json` are the authoritative API schema, including validation and error responses.

The frontend's `archiveSearchOptions(method, request)` in `archive-search/api.ts` supplies TanStack Query options for searches. Download history uses IndexedDB database `astro-lc-downloads`: its `entries` store holds metadata and its `files` store holds FITS blobs keyed by the history entry's `id`. History storage is independent of the in-memory studio workspace.

## FITS decoding and observations

`load-fits.ts` starts `fits.worker.ts` for each load and terminates it after completion, failure, or cancellation. `fits-file.ts` reads FITS framing and numeric values, decompressing gzip with the browser's `DecompressionStream`. The worker decodes an observation with `extractObservation`, awaits default pixel extraction with `applyDefaultPld(engine, observation)` from `computation/default-light-curve.ts`, and transfers the resulting typed arrays back to the UI. The transfer list includes uncertainty arrays and deduplicates buffers. The FITS inspector uses a separate worker and can inspect file data independently of whether a light curve can be extracted.

Browser algorithm execution is composed in `features/studio/computation/`, with pure data adapters in `features/studio/model/` and transport in `features/studio/workers/`. All computation workers create their engine through `workers/studio-astro-engine.ts`. The engine separates scientific operations from implementation selection and returns owned arrays plus execution provenance. Layer extraction and period preprocessing use independently selected operations; successful period workers stay warm between jobs. See [browser computation](browser-computation.md) for contracts, runtime lifecycle, and future WASM adapter integration.

`extractObservation` in `fits.ts` finds a suitable table, removes rows whose time is nonfinite, and sorts the remaining rows by time. In the returned `FitsObservation`:

- `observation.time[i]` is the decoded time for sorted observation cadence `i`; `observation.timeLabel` is its display label derived from column and FITS header information.
- `observation.mission` is decoded from FITS `MISSION`, with a TESS inference when primary `TELESCOP` is `TESS`. It is `null` when unavailable and selects PLD's mission defaults.
- `observation.series[j].name`, `observation.series[j].unit`, and `observation.series[j].flux[i]` identify a flux series and its value at cadence `i`. Light-curve files read scalar flux columns, excluding error and background columns. `observation.series[j].fluxError[i]`, when present, comes from the matching scalar `<FLUX_COLUMN>_ERR` column and follows the same time sort.
- `observation.quality.name` identifies the decoded quality column and `observation.quality.flags[i]` is aligned to cadence `i`; `observation.quality` is `null` when absent.
- For pixel files, `observation.pixelFrames.values` stores the pixel cube in original FITS row order, with the first spatial axis varying fastest. `observation.pixelFrames.cadenceRows[i]` maps sorted cadence `i` to its original FITS row. `observation.pixelFrames.median[p]` is pixel `p`'s median across finite pixel values in all stored table rows; it is not filtered by quality or finite observation time. `observation.pixelFrames.min` and `.max` span finite pixel values in the cube.
- `observation.pixelFrames.errors` stores FITS `FLUX_ERR` in the same row/pixel layout as `observation.pixelFrames.values`, independently applying its column's scaling and precision. It is `null` when a compatible error column is absent. `observation.pixelFrames.pipelineMask` preserves pixels marked with bit value 2 in the FITS `APERTURE` extension; `null` distinguishes a missing/invalid extension from a valid all-false mask.
- After successful default extraction, `observation.aperture.kind` is `threshold`, `observation.aperture.pixels` stores the actual source indices, and `observation.aperture.pixelCount` stores their count. `observation.aperture` is `null` before extraction or when default extraction fails. `observation.pixelFrames` is `null` when no usable pixel cube is available.

For a pixel file, `extractObservation` initializes `observation.series[0].name` as `PLD Flux` with an aligned NaN placeholder. `applyDefaultPld` replaces `observation.series[0].flux` and `observation.series[0].fluxError` with computed arrays; `observation.series[0].processing.method` is `pld` and `observation.series[0].processing.status` is `ready`. On failure, `observation.series[0].processing.status` is `unavailable` and `observation.series[0].processing.message` explains the error. There is no raw-sum fallback. Pre-extracted scalar light curves bypass PLD.

## PLD extraction and numerical compatibility

The real-data Create Layer parity investigation is documented in
[Lightkurve workflow parity](lightkurve-parity.md). Exact equality between
the production libraries' `result.flux` and native `LightCurve.flux.value` is
established for 1,423 same-grid configurations; another 48 SFF cases have exact
retained samples and a deferred original-cadence output contract. The actual
`LayerWorkerResponse.flux` comparisons preserve frontend dtype transitions and
still differ in 1,125 cases, all reproduced by the frontend-input replay.
The older tolerance-based reference tests remain separate functional checks.
The subsequent [algorithm fixes](lightkurve-algorithm-fixes.md) separate native-input
numerical tests from deferred frontend precision boundaries. The latest
[closure evidence](lightkurve-parity-closure.md) records exact native-input
algorithm comparisons and separately deferred frontend input/output contracts.

`extractPldFlux` in `src/lib/correctors/pldcorrector/pldcorrector.ts` implements the numerical stages and defaults of upstream [`PLDCorrector`](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/pldcorrector.py), pinned at revision `f762d52b09f0e928b691e4a5700dcb849fcbcb27`. It returns `result.flux`, `result.fluxError`, and `result.diagnostics` without mutating the input pixel cube. A source aperture sum and quadrature error are internal prerequisites; they are not separate chart layers or selectable extraction methods.

When no source indices are passed, the source mask follows the reference constructor: a 3σ robust threshold using `1.4826 × median absolute deviation` and the four-connected region nearest the image center. This is independent of the existing interactive auto-selection heuristic. The regressor defaults are mission-dependent:

| Setting                                  | K2             | Other missions, including TESS |
| ---------------------------------------- | -------------- | ------------------------------ |
| `PldOptions.pld_order`                   | 3              | 1                              |
| `PldOptions.pca_components`              | 16             | 3                              |
| `PldOptions.pld_aperture_mask`           | Threshold mask | Empty mask                     |
| `PldOptions.normalize_background_pixels` | `true`         | `false`                        |

Both paths default to background pixels fainter than the robust median threshold, a spline with `floor(retained cadences / 50)` degrees of freedom and degree 5, five fit/clip iterations at 5σ, and `PldOptions.restore_trend = true`. The correction uses centered PCA bases, higher-order combinations when applicable, Gaussian coefficient priors, weighted regression, iterative residual clipping, median model subtraction, and optional restoration of the fitted stellar spline. `PldOptions.propagate_errors` enables the reference-style stochastic 100-draw model-uncertainty estimate; `PldOptions.random_seed` provides reproducibility within the browser implementation. `src/lib/correctors/pldcorrector/pld-numerics.ts` holds these numerical helpers. The library owns its input and result contracts in `pld-types.ts` and has no dependency on studio or FITS types. `FitsObservation` structurally satisfies `PldInput`; decoding, worker scheduling, layer state, and UI integration remain in `features/studio`.

`pld-pca.ts` implements the upstream fbpca randomized projection/power-iteration
path and NumPy-compatible MT19937 uniforms. It replaces the earlier full-SVD
substitution. Regression preserves source-dtype weighting operations. Both
correctors call `solveDenseLinearSystem(matrix, target)` in
`src/lib/numerics/lapack/lapack-linear-solve.ts`, which computes its own pivoted
LU factors and lower/upper vector solves. It does not require a positive-definite
Cholesky factor or invoke a native service. The
[solver receipt](lightkurve-linear-solve-closure.md) checks coefficient arrays
exactly on real and independent systems. Normal-matrix
entries retain their independently rounded values rather than mirroring one
triangle. Dense splines share the corrected de Boor evaluator; its contracted
operations use the independent library helper
`src/lib/numerics/ieee754/ieee754-arithmetic.ts`.
`pld-pca-qr.ts` reconstructs the native Householder arithmetic in the measured
long-reflector domain. `src/lib/numerics/blas/` holds the shared C/F matrix-vector
and PCA matrix-product kernels; their storage-layout arguments are explicit at
integration boundaries. Unsupported kernel shapes retain mathematically valid
fallbacks without a native bit-equivalence claim. Strict exact-array workflow
reports remain separate from the older tolerance-based regression fixtures.

`result.diagnostics.aperturePixels`, `result.diagnostics.pldPixels`, and `result.diagnostics.backgroundPixels` identify the resolved masks. `result.diagnostics.model`, `result.diagnostics.pixelModel`, `result.diagnostics.backgroundModel`, and `result.diagnostics.splineModel` expose the fitted components. `result.diagnostics.retainedCadenceIndices` maps retained fit data back to `observation.time`; returned flux arrays preserve that original length and place NaN at removed cadences. `result.diagnostics.fitMask` identifies the observations used after fitting masks and clipping. The current quality policy is `result.diagnostics.qualityPolicy = "input-cadences"`; PLD consumes loaded observations rather than applying the separate chart's quality-visibility checkbox.

Missing `observation.pixelFrames.errors`, invalid aperture errors, incompatible regressors, invalid spline settings, and oversized fits produce explicit errors. Before allocating regressors or splines, the browser preflights polynomial expansion and total model size against 2,048-column and 8,000,000-element limits. These failure cases leave the original FITS bytes and pixel arrays available for inspection.

Regressor pixels must have the same finite-value support at every retained cadence. The port deliberately rejects changing pixel identities rather than reproducing upstream's per-row compaction, which can splice different physical pixels into one regressor and suppress a transit. Pixels that are consistently nonfinite may still be omitted. Float32 aperture data preserves NumPy's reduction precision when calculating the coefficient prior; its pairwise reduction is attributed separately in `NUMPY_LICENSE`.

`apps/web/tests/fixtures/generate-pld-reference.py` generates golden fixtures offline using the pinned upstream code and checks the source hashes of `pldcorrector.py`, `regressioncorrector.py`, and `designmatrix.py`. The resulting `pld-reference.json` records the upstream revision, Python package versions, inputs, masks, options, corrected flux/errors, and diagnostic components. `pld-parity.test.ts` compares ordinary fixtures using fixed absolute flux tolerances. The high-baseline float32 case additionally checks `reference.highBaseline.priorSigma` exactly and bounds flux disagreement to one quarter of the source aperture sum's float32 ULP; it does not claim millielectron precision when the stored flux resolves only 8 e⁻/s.

Matching the algorithm and defaults does not imply global bit-for-bit parity. Upstream randomized PCA can produce arbitrary null-space bases for rank-deficient pixel sets; those bases feed higher-order PLD terms and affect the fitted result. `result.diagnostics.warnings` reports when requested PCA components include numerical null directions. Default-source warnings are surfaced through `observation.series[0].processing.message`, and custom worker results propagate the same warning for their ready layers. In a rank-deficient nine-pixel K2 investigation, a roughly `1e-13` input perturbation changed the upstream corrected flux by about `5 e⁻/s`. The test fixtures and their tolerances establish the verified compatibility cases; they do not establish a universal numerical bound. Stochastic propagated-error draws likewise need distribution-level validation rather than identical random samples.

## Layer configuration and operations

[Layer configuration and light-curve operations](layer-operations.md) defines the ownership boundary: `LightCurveLayer.config` produces a base curve through extraction/correction, while Remove Outliers is an operation on that curve, corresponding to Lightkurve's `LightCurve.remove_outliers()`. The current checkbox stores layer IDs in `StudioDataset.outlierLayers` and filters derived chart points; the operation reference documents supported behavior, usage, parameters, limitations, and filter interactions.

## Workspace and layer state

`StudioProvider` owns a context-scoped `StudioStore`. `StudioState.datasets`, `.activeId`, `.cadenceIndex`, `.isPlaying`, `.selectedPixels`, and `.aperturePreview` hold session state. `StudioDataset.activeLayerId` saves the explicitly selected visible layer, independently of `StudioDataset.hiddenLayers`. Layer IDs are `source:<name>`, `pixel:<index>`, and `aperture:<id>`; temporary extraction preview uses `preview`. Hiding or removing the active layer selects another visible layer, and no visible layers sets `StudioDataset.activeLayerId` to `null`. Comparing several curves never falls back to a hidden original source.

`StudioDataset.apertures[].pixels` stores reusable masks. `StudioState.aperturePreview` and `.previewConfig` hold an uncommitted builder draft; saving a mask or cancelling the draft does not mutate a light curve. Applying a mask updates the active custom layer’s `StudioDataset.layers[].config`, and `.apertureLabel`. Imported source and individual-pixel edits use `StudioDataset.layerOverrides.get(layerId).config` and `.apertureLabel` so the layer ID remains stable. Applying preserves the extraction method and other settings; SFF series input becomes pixel input to honor the aperture. No edit changes `FitsObservation.series[].flux`, `FitsObservation.pixelFrames.values`, or `StudioDataset.file`.

`useActiveLayer()` selects the already-published `DatasetLayerSnapshot.activeLayer` for Pixels and both analysis headers; it does not resolve metadata or fall back to another source. `StudioDataset.analysis.hideFlagged` is the shared quality policy for the main chart and analysis. `StudioDataset.outlierLayers` stores each layer’s clipping toggle. Switching datasets clears diagnostic pixel selection, cadence, playback and drafts; each dataset retains its active layer (if still available), committed masks, clipping and analysis settings. These values are in memory, not persisted by download history.

## Aperture computation and chart display

`evaluateThresholdMask()` computes a robust cutoff from `FitsObservation.pixelFrames.median` using the median and `1.4826 × MAD`. `StudioStore.syncActiveExtractions()` requests committed custom/override configurations and the temporary SAP preview through the dataset’s `LayerExtractionStore`. The worker initializes once per dataset and subsequently receives compact configurations. `layerConfigCacheKey()` identifies results by extraction settings, including canonical pixel indices. Pending, ready and unavailable results use `LayerCurveState.status`; ready arrays are `LayerCurveState.flux` and `.fluxError`, with the resolved mask in `.aperturePixels`. Requests coalesce preview edits, cache finished extractions, and ignore obsolete responses.

`resolveLayerDefinitions()` resolves source/pixel/custom/preview identity and metadata in `layer-snapshot.ts`. `LayerSnapshot.origin` identifies origin independently of `.method`; imported series without a known correction have `.method = null`. `.unit` preserves the scientific result’s explicit `fluxUnit`, including `null`. `.aperture.pixels` uses the ready worker mask or committed custom mask; `[]` is a known empty mask and `null` means no known mask. `.aperture.pixelCount` preserves original count-only metadata. `.pixelDisplayMask` explicitly defines pixel inspection masking, so UI components do not infer image policy from origin or method. Saved-mask hover/pin remains a separately captioned visual preview.

`LayerSnapshotCache` is dataset-scoped. `LayerSnapshot.data` is a discriminated result: pending, unavailable with `.message`, or ready with `.raw` and `.processed`. `processLayerFlux()` selects finite time/flux, applies quality exclusion, and clips outliers once. It creates `LayerSnapshot.data.processed.curve` (native-time `NativeLayerCurve`) and `.points` with the same original cadence identity. `.curve.sourceIndices` maps retained rows to `FitsObservation.time`. NaN uncertainties remain aligned rather than deleting otherwise-valid observations. Pending/unavailable snapshots expose no usable old arrays, while zero retained rows produce ready-empty arrays. Warnings are separate snapshot `.warnings` metadata.

The cache retains numerical `.data` references per layer across focus A → B → A, rename, visibility changes, and unrelated worker completion. Diagnostic pixel raw arrays are cached by observation and pixel index, so removing another selected pixel does not rebuild them. Deleted layer entries and removed datasets release their caches. Getters return already-published objects without computing or scheduling. `useLayerSnapshot()` uses `useSyncExternalStore` against `StudioStore.subscribe` and `StudioStore.getLayerSnapshot(datasetId)`, so extraction-only changes are observable even if the saved dataset reference is unchanged. Cadence playback leaves this snapshot unchanged.

`StudioStore` schedules `PeriodAnalysisStore.request()` on committed input changes and extraction completion. Its job identity uses active layer ID, numerical `.data`, quality policy, and search options, including pending inputs that have no curve. Saved state, canonical snapshots, the prepared analysis input, and `StudioDataset.analysis.selectedIndex` resets are committed before the period store can notify subscribers. Metadata-only edits preserve the candidate and job. Inactive extraction completion refreshes only that dataset’s snapshot. The period store cancels obsolete calculations and ignores their replies.

`analysisFluxInput()` accepts a native processed curve and converts only its time column and time metadata to days. Its memoized `PreparedLayerInput.curve` preserves flux, uncertainties, and cadence-index references. Unsupported time units create `PreparedLayerInput.error` without making the native layer unavailable. `usePeriodAnalysis()` reads the same active snapshot and subscribes to results without scheduling in an effect. Periodogram renders `PeriodSearchResult`; Folded Flux uses that result’s `.curve`, `.period`, and `.transitTime`.

`FluxCharts`, Flux Distribution, Pixels, headers, status messages, aperture footers, and Operations consume the canonical snapshot. `layerChartSeries()` applies optional display normalization to published points; `layerHistogram()` bins published retained flux; `layerApertureLabel()` only formats resolved metadata. No consumer resolves extraction keys or repeats cadence filtering/clipping. Distribution follows `DatasetLayerSnapshot.activeLayer` rather than storing a separate series index, with local display filters scoped by active ID and unit. Pixel images read the original cube and pass through `LayerSnapshot.pixelDisplayMask`.

The Vite build emits `dist/pld-third-party-notices.txt` from the library's `LICENSE` and `NUMPY_LICENSE` files so production distributions retain the complete upstream notices.

Run focused frontend tests with `bun test apps/web/tests`. `fits.test.ts` checks FITS scaling, uncertainty decoding, cadence mapping, default PLD extraction and unavailable inputs. `pld.test.ts` and `pld-parity.test.ts` cover numerical behavior and upstream fixtures. `pld-aperture-store.test.ts` covers worker scheduling, deduplication, cached results and stale-response handling. `saved-aperture.test.ts` covers editable aperture masks, `layer-snapshot.test.ts` covers shared consumer projections and numerical identity, and `studio-layer-analysis.test.ts` covers atomic notifications, per-dataset worker isolation, aperture/clipping edits, and obsolete replies. `layer-visibility.test.ts` covers visible-focus fallback. These tests do not replace browser interaction testing.
