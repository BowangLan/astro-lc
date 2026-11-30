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

[Layer configuration and light-curve operations](layer-operations.md) defines the ownership boundary: `LightCurveLayer.config` produces a base curve through extraction/correction, while Remove Outliers is an operation on that curve, corresponding to Lightkurve's `LightCurve.remove_outliers()`. The current checkbox stores layer IDs in `Dataset.outlierLayers` and filters derived chart points; the operation reference documents supported behavior, usage, parameters, limitations, and filter interactions.

## Workspace and layer state

`StudioPage` owns `workspace.datasets`, `workspace.activeId`, `workspace.cadenceIndex`, `workspace.isPlaying`, `workspace.selectedPixels`, and `workspace.aperturePreview`. Each `workspace.datasets[]` item holds its `observation`, original `file`, `apertures[]`, `nextApertureId`, and `hiddenLayers`. Switching datasets clears the shared cadence, playback, diagnostic pixel selection, and aperture preview; the dataset's aperture definitions and layer visibility remain while it is open. These values are in memory, not persisted by download history.

Each saved `Dataset.apertures[]` item has `id`, `name`, and `pixels`: the latter is a snapshot of flat spatial pixel indices. `workspace.selectedPixels` is a separate map from diagnostic pixel index to display color. `workspace.aperturePreview` is a temporary array of proposed indices, or `null` outside auto-select. Cancel clears that preview; applying creates an aperture and clears the diagnostic selection. Neither operation modifies `observation.pixelFrames.values` or the original `Dataset.file`.

`Dataset.hiddenLayers` stores hidden layer IDs. `layer-visibility.ts` constructs visible IDs using `source:<name>`, `pixel:<index>`, and `aperture:<id>`; the preview uses `preview`. `CurveLayers` renders the common toggle and optional layer-specific actions. `useActiveLayer` derives the Pixels window's label, color, and aperture from visible layers: one visible aperture uses its mask; one source or pixel uses the original image; multiple visible layers fall back to the source whose `observation.series[j].processing.method` is `pld`, or the first source if absent, regardless of whether that source is visible. No visible layers produces no active label and shows the original image.

For an aperture image, `PixelChart` displays zero for coordinates outside `ApertureLayer.pixels` and the underlying frame value inside it. It does not change the stored cube. Hover and keyboard inspection use that same zero-outside-mask interpretation; selection is disabled in the aperture view. `workspace.cadenceIndex` is shared by the light-curve and pixel windows; `null` selects the median image. The shared cadence readout clears the selection through the same callback used by the timeline.

## Aperture computation and chart display

`selectBrightPixels` in `aperture-photometry.ts` computes the spatial median and population standard deviation of finite values in `observation.pixelFrames.median`. Its cutoff is `median + sigma * standardDeviation`; selected indices have values strictly greater than the cutoff. The auto-select UI stores its threshold and manual edits as temporary UI state. A threshold change recomputes the mask, discarding manual edits. The original median image is used regardless of the currently displayed aperture.

`usePldApertures` requests extraction for the current preview and saved apertures through `PldApertureStore`. The store initializes `pld.worker.ts` with a cloned observation once, preserving the main-thread cube for image inspection; later requests contain only an ID, canonical aperture key, and pixel indices. The worker calls the same `extractPldFlux` implementation used for the default source and transfers computed flux/error arrays back. Preview edits are coalesced for 120 ms; the current preview has queue priority. The store deduplicates equivalent pixel sets, caches completed results with a budget of 24 entries plus requested layers, rejects stale responses by request ID/key and worker generation, and terminates its worker on close. Naming or showing/hiding a layer does not invalidate its fit.

Each store entry has `PldCurveState.status` equal to `pending`, `ready`, or `unavailable`. Ready entries hold `PldCurveState.flux`, `PldCurveState.fluxError`, and any `PldCurveState.warnings`; unavailable entries hold `PldCurveState.message`. `FluxCharts` keeps the layer controls available during calculation, displays pending/failure messages and ready-state sensitivity warnings, and plots only ready corrected arrays. It never displays an aperture sum as a temporary PLD preview.

`FluxCharts` builds plotted points from the source arrays and derived pixel/aperture arrays. **Hide flagged cadences** filters by `observation.quality.flags[i] === 0`; nonfinite flux values are omitted. **Normalize flux** divides each visible layer by the median of its finite, quality-filtered plotted values; a nonpositive median causes that layer to be omitted with a message. These display transformations do not update the underlying arrays. The flux-distribution histogram reads `observation.series[seriesIndex].flux`: an original FITS column for scalar light curves, or computed `observation.series[0].flux` from default PLD for pixel files. It excludes custom aperture and individual pixel layers.

The Vite build emits `dist/pld-third-party-notices.txt` from the library's `LICENSE` and `NUMPY_LICENSE` files so production distributions retain the complete upstream notices.

Run focused frontend tests with `bun test apps/web/tests`. `fits.test.ts` checks FITS scaling, uncertainty decoding, cadence mapping, default PLD extraction and unavailable inputs. `pld.test.ts` and `pld-parity.test.ts` cover numerical behavior and upstream fixtures. `pld-aperture-store.test.ts` covers worker scheduling, deduplication, cached results and stale-response handling. `aperture-photometry.test.ts` retains coverage of the editable auto-selection heuristic, and `layer-visibility.test.ts` covers active-layer resolution. These tests do not replace browser interaction testing.
