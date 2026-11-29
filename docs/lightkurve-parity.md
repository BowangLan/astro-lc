# Lightkurve → Create Layer workflow parity

This document records the baseline investigation before numerical fixes. Follow-up
changes are in [Lightkurve algorithm fixes](lightkurve-algorithm-fixes.md), with
the latest controls and constraints in
[Lightkurve parity closure](lightkurve-parity-closure.md). The result JSON linked
below is retained as the baseline evidence. Counts and findings below describe
that historical baseline.

At baseline, the application did **not** have exact Lightkurve parity. The measured
workflow grid contains 1,768 configurations across three targets and eight data
products. There are 46 exact matches, all SAP, and 1,365 numerical mismatches.
No PLD or SFF configuration that returned arrays in both implementations matched
exactly. Extraction implementations were left unchanged by this investigation.

The complete saved evidence is in [lightkurve-parity-results.json](lightkurve-parity-results.json).
Each `results[]` entry saves its `config`, `dataset`, `label`, `status`, and
`validationErrors`. Successful array comparisons also save `flux.mismatches`,
`flux.firstMismatch`, `flux.maxAbsoluteError`, `flux.rmse`, and the separate `time`
comparison. These diagnostics are derived from the arrays; they are not acceptance
tolerances. Raw reference and application arrays remain in the ignored local cache.

## Official workflows and application boundary

Research sources, consulted November 29, 2026:

- [Searching and downloading mission data](https://lightkurve.github.io/lightkurve/tutorials/1-getting-started/searching-for-data-products.html):
  target-pixel files, archived light curves, community HLSPs, and TESS FFI cutouts.
- [Using target-pixel files](https://lightkurve.github.io/lightkurve/tutorials/1-getting-started/using-target-pixel-file-products.html):
  reading a saved FITS product is another entry point to the same pixel workflow;
  `quality_bitmask=0` exposes cadences without the default quality filtering.
- [Custom aperture photometry](https://lightkurve.github.io/lightkurve/tutorials/2-creating-light-curves/2-1-custom-aperture-photometry.html)
  and [SAP API](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.KeplerTargetPixelFile.extract_aperture_photometry.html):
  pipeline, threshold, full-stamp, and custom boolean apertures; flux and centroid estimators.
- [PLD tutorial](https://lightkurve.github.io/lightkurve/tutorials/2-creating-light-curves/2-3-k2-pldcorrector.html)
  and [PLD correction API](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.correctors.PLDCorrector.correct.html):
  construct a pixel corrector and pass correction options to `.correct()`.
- [SFF API](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.correctors.SFFCorrector.correct.html):
  correct an extracted or archived light curve using its centroid columns.
- [`to_lightcurve` API](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.KeplerTargetPixelFile.to_lightcurve.html):
  convenience shortcuts for the extraction and correction workflows.

| Input                                   | SAP workflow                                | PLD workflow                                              | SFF workflow                                                            |
| --------------------------------------- | ------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------- |
| Kepler/K2/TESS TPF                      | `tpf.to_lightcurve(method="sap", ...)`      | `tpf.to_corrector("pld", aperture_mask=...).correct(...)` | `tpf.to_lightcurve(method="sap", ...).to_corrector("sff").correct(...)` |
| TESSCut FFI cutout                      | Same TPF workflow                           | Same TPF workflow                                         | Same TPF workflow; upstream warns SFF is unsuitable for TESS motion     |
| Archived SAP/PDCSAP light curve         | Cannot extract pixels from a 1D light curve | Requires pixel data                                       | `lk.read(path, flux_column=...).to_corrector("sff").correct(...)`       |
| Community light curve (QLP here)        | Requires pixel data                         | Requires pixel data                                       | Requires usable centroid columns; this QLP product has none             |
| Local upload of any of these FITS bytes | Same corresponding workflow                 | Same corresponding workflow                               | Same corresponding workflow                                             |

Only `sap`, `pld`, and `sff` are in scope. CBV and PRF are excluded. Multi-quarter
stitching, flattening, normalization, period searches, background subtraction
outside the configured corrector, and plotting are later or different operations.

In Lightkurve 2.6.0, `to_lightcurve(method="pld", **kwargs)` forwards `kwargs` to
the corrector constructor and invokes `.correct()` without correction arguments.
`to_lightcurve(method="sff", **kwargs)` forwards `kwargs` to SAP extraction and
then invokes SFF `.correct()` without arguments. The oracle uses the explicit
documented workflows above so the saved `config` values actually reach the
correction API. The run records upstream source SHA-256 values in
`referenceEnvironment.sourceHashes`, rather than assuming a moving documentation
site describes the installed source byte for byte.

The application path under test is:

1. `openFits()` and `extractObservation()` decode the shared FITS input.
2. `defaultLayerConfig()` supplies the dialog defaults; matrix overrides become
   the actual `ActiveLayerConfig` sent to `layer-extraction.worker.ts`.
3. That real worker produces `LayerWorkerResponse.flux`.
4. The UI's `LayerExtractionStore` assigns that array directly to the ready
   `LayerCurveState.flux` value in its snapshot.

The harness compares step 3, before chart presentation. It runs Bun workers and
does not automate the dialog or a browser. It does not substitute another
TypeScript extraction implementation or compare the application's default source
`observation.series[0].flux` as a proxy for a created layer.

## Targets, input selection, and download reuse

| Target                  | Products                                         | Observation                                             |
| ----------------------- | ------------------------------------------------ | ------------------------------------------------------- |
| KIC 4758604             | `kepler-tpf`, `kepler-lc`                        | Kepler Q0, long cadence                                 |
| K2-199 / EPIC 212779596 | `k2-tpf`, `k2-lc`                                | K2 Campaign 6, long cadence                             |
| L 98-59 / TIC 307210830 | `tess-tpf`, `tess-lc`, `tess-qlp`, `tess-cutout` | TESS Sector 2, SPOC 120 s; QLP/5×5 TESSCut FFI products |

The two Kepler files were imported from existing local downloads. K2 and TESS
TPF searches were performed once and their ECSV tables were saved in
`.cache/lightkurve-parity/searches/`. The selected archive identities and URLs are
now locked in [products.json](../scripts/lightkurve-parity/products.json), so
subsequent runs never repeat those searches. The remaining paired LC/QLP products
use explicit archive identities. Preparation downloads each missing raw product
once, with no HEAD or verification re-downloads. Parameter changes never fetch
new data.

`products[].sha256` pins archived file bytes. `products[].scienceSha256` pins the
concatenated data bytes from all non-primary FITS HDUs. TESSCut changes checksum
timestamps in headers, so its scientific payload is pinned separately from the
per-download receipt's raw `sha256`. The cache verifies receipts before reuse.

Both runtimes read exactly the same derived FITS file, checked against
`sources[].sha256`. The default `finite` input selection is explicit preprocessing:

- Start with finite `TIME` rows, preserving all quality flags.
- For pixel files, require at least one finite, nonzero `FLUX` pixel in the frame.
- For light-curve files, require finite available `SAP_FLUX`, `PDCSAP_FLUX`, and
  `KSPSAP_FLUX`, positive finite corresponding errors when present, and finite
  `MOM_CENTR1`/`MOM_CENTR2` when present.
- Sort by `TIME` and uniformly select up to 512 rows over the entire observation.
  Kepler yields 473 TPF cadences and 469 LC cadences; the other products yield 512.
- Keep pixel values, FITS storage types, aperture extensions, and quality flags.
  No flux normalization or interpolation is applied.

The derived input receipt's `originalRows` saves the zero-based original FITS row
indices. `--selection raw` retains all finite-time rows before the same sampling
and allows testing upstream rejection of missing flux. `--cadences` changes the
sample cap. These are tests of real, sampled observations, not full-resolution,
full-sector or full-campaign validation. In particular, correction results from a
512-row sample must not be presented as the full product's correction result.

## Exact acceptance rule

`LightCurve.flux.value` is compared element by element with
`LayerWorkerResponse.flux`. Every finite value must be numerically identical;
there is no absolute/relative tolerance, rounding, rescaling, or normalization.
Corresponding NaNs represent the same missing observation, signed zero compares
numerically equal, and infinities must have the same sign. This is numerical
array equality, not byte equality between float32 and float64 storage.

The native upstream array length and `LightCurve.time.value` must also match the
worker input `FitsObservation.time`. Upstream output is never padded or aligned
after correction to manufacture agreement. Every array-producing comparison in
this run has matching times and lengths, so the reported numerical mismatches
are not cadence-alignment artifacts.

`flux_err` values are retained in cache artifacts and probed in stage diagnostics,
but the acceptance target is the requested flux number array. Error strings and
warnings are retained separately. `both-error` means both sides failed; it does
not mean identical exceptions and does not count as exact flux parity.

## Parameter coverage and limits

The built-in `workflows` suite is a bounded, reproducible workflow grid. It does
**not** exhaust every interaction across every parameter. Continuous numeric
domains, arbitrary custom masks, and arbitrary breakpoint lists cannot be
exhausted. The executable definition is
[parity-matrix.ts](../scripts/lightkurve-parity/parity-matrix.ts).

All eight data sources cross the three active methods. Unavailable combinations
are enumerated and saved as `unsupported-source`. Each applicable source gets:

- **SAP:** full Cartesian product of seven `apertureMask` presets × three
  `fluxMethod` values × two `centroidMethod` values. For the threshold preset,
  also cross `threshold ∈ {1,3,5}` × `referencePixelMode ∈ {center,all,custom}`.
  `customPixels` uses the center and an adjacent pixel. The custom reference uses
  the saved default `referencePixelCol`/`referencePixelRow` center coordinates;
  arbitrary off-center reference positions are not covered.
- **PLD:** full Cartesian product of seven `apertureMask` presets ×
  `pldOrder ∈ {null,1,2,3}` × `pcaComponents ∈ {null,3}` ×
  `restoreTrend ∈ {false,true}`. Separate one-property sweeps cover
  `pldApertureMask ∈ {auto,default,pipeline,threshold,all,background,empty,custom}`,
  every `backgroundApertureMask` preset, `splineNKnots ∈ {8,16}`,
  `splineDegree ∈ {1,3}`, both `normalizeBackgroundPixels` booleans,
  `sparse=true`, `cadenceMask=unflagged`, `sigma=3`, `niters=1`,
  `propagateErrors=true`, and `randomSeed=0`. Defaults cover the remaining values,
  including null automatic settings. Custom regressor/background masks use the
  same two-pixel selection.
- **SFF on pixels:** full Cartesian product of seven `apertureMask` presets ×
  three `fluxMethod` values × two `centroidMethod` values × both `restoreTrend`
  booleans × both `sparse` booleans.
- **SFF on archived series:** each parsed `seriesName` × both `restoreTrend`
  booleans × both `sparse` booleans. SAP and PDCSAP are tested independently.
- **SFF sweeps:** `windows ∈ {1,4}`, `bins ∈ {3,8}`, `timescale ∈ {0.5,3}`,
  `breakindex ∈ {[],[midpoint]}`, `degree ∈ {1,2}`, `cadenceMask=unflagged`,
  `sigma=3`, `niters=1`, `propagateErrors=true`, and `randomSeed=0`.
  Dialog defaults cover `windows=20`, `bins=5`, `timescale=1.5`,
  `breakindex=null`, `degree=3`, `sigma=5`, `niters=5`, and the other booleans.

The default config is also tested independently. Generated correction cases use
`randomSeed=42`; a saved null seed is tested in the dialog-default case. Lightkurve
has no `random_seed` correction keyword, so the oracle uses `np.random.seed()`.
Seeding Python and TypeScript does not make their different random generators or
PCA implementations interchangeable. No stochastic case receives a relaxed
flux acceptance criterion.

`--domains FILE` enables a true full Cartesian product across every field/domain
specified for a method, overlaid on its dialog defaults. The built-in workflow
grid for that method is replaced, and its independent dialog-default case remains.
Use [domains.example.json](../scripts/lightkurve-parity/domains.example.json) as a
starting point. The example is provided for extension and was not part of the
reported 1,768-case run. Split grids above the 100,000-case per-source limit.

### Field mappings

All paths below refer to a saved `results[].config` object. Python and the worker
adapt these separately; the oracle never consumes a mask or result calculated
by the TypeScript algorithms.

| Saved config fields                                                         | Lightkurve call/input                                                                                                             |
| --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `apertureMask`, `customPixels`                                              | `aperture_mask`, resolved independently using TPF masks or a 2D boolean custom mask                                               |
| `threshold`, `referencePixelMode`, `referencePixelCol`, `referencePixelRow` | SAP `tpf.create_threshold_mask(threshold=..., reference_pixel=...)`                                                               |
| `fluxMethod`, `centroidMethod`                                              | SAP `flux_method`, `centroid_method`                                                                                              |
| `pldOrder`, `pcaComponents`                                                 | PLD `.correct(pld_order=..., pca_components=...)`                                                                                 |
| `pldApertureMask`, `pldCustomPixels`                                        | PLD `pld_aperture_mask`; `auto` omits the argument                                                                                |
| `backgroundApertureMask`, `backgroundCustomPixels`                          | PLD `background_aperture_mask`                                                                                                    |
| `splineNKnots`, `splineDegree`, `normalizeBackgroundPixels`                 | PLD `spline_n_knots`, `spline_degree`, `normalize_background_pixels`                                                              |
| `inputSource`, `seriesName`                                                 | SFF input is an independently extracted TPF light curve or `lk.read(..., flux_column=seriesName.lower())`                         |
| `windows`, `bins`, `timescale`, `breakindex`, `degree`                      | SFF correction keywords with the same names                                                                                       |
| `restoreTrend`, `sparse`, `sigma`, `niters`, `propagateErrors`              | `restore_trend`, `sparse`, `sigma`, `niters`, `propagate_errors`                                                                  |
| `cadenceMask`                                                               | `all` omits `cadence_mask`; `unflagged` supplies `QUALITY == 0` / `SAP_QUALITY == 0` as the fit mask, not a reader quality filter |
| `randomSeed`                                                                | `np.random.seed(seed)`; null uses the oracle's recorded seed 42                                                                   |

`apertureMask=default` is resolved by SAP for the target aperture. In the worker's
PLD regressor/background adapter, a `default` preset maps to `threshold`; the
oracle explicitly follows that integration mapping. For SFF extraction,
`inputSource=tpf` uses the configured SAP mask/reduction/centroid method and SAP's
default threshold settings, since `SffLayerConfig` has no threshold fields.

## Measured results

| Method | Exact flux and time | Array mismatch | App error only | Upstream error only | Both error | Unsupported |
| ------ | ------------------: | -------------: | -------------: | ------------------: | ---------: | ----------: |
| SAP    |                  46 |            288 |             12 |                   0 |         18 |           4 |
| PLD    |                   0 |            470 |              0 |                   0 |         86 |           4 |
| SFF    |                   0 |            607 |             48 |                  33 |        120 |          32 |
| Total  |                  46 |          1,365 |             60 |                  33 |        224 |          40 |

The matrix intentionally includes edge configurations that the dialog blocks.
`results[].validationErrors` distinguishes those from configurations accepted by
the dialog validator. There are 208 `both-error` cases with validation errors and
16 `both-error` cases with no validation errors. All 40 unsupported combinations
also have validation errors. The 60 app-only failures and 33 upstream-only
failures have no dialog validation errors, so those cannot be dismissed as
deliberately invalid UI inputs.

Representative default-case maximum absolute flux differences (e⁻/s):

| Source            |                 SAP |             PLD |            SFF |
| ----------------- | ------------------: | --------------: | -------------: |
| Kepler TPF        |      0.006103515625 |    1.2152102895 |  27.5509893811 |
| K2 TPF            | 0.04515838623046875 |  107.2353684690 | 459.8275618149 |
| TESS SPOC TPF     |  0.0058441162109375 | 0.0008186836421 |  22.6784341943 |
| TESSCut           |       0.00244140625 | 0.0007408040874 |  64.5323572612 |
| Kepler LC, PDCSAP |                   — |               — |   0.0114990154 |
| K2 LC, PDCSAP     |                   — |               — |   0.0251428057 |
| TESS LC, PDCSAP   |                   — |               — |   0.0044301294 |

Exact values and the first differing array elements are saved in the result JSON;
the rounded table is for readability only.

### Historical localized gaps

The baseline's controlled stage probes are indexed in the local
[investigation archive](lightkurve-investigation-archive.json). The findings
below describe that original snapshot, before the fixes. They are derived
probes, not substitute acceptance tests.

1. **SAP precision:** `sap.aperturePixels.exact` is true for every default pixel
   source. `appSapMatchesFloat64Reduction.exact` and
   `float32ReductionMatchesNative.exact` are also true for each default source.
   Thus the application reproduces the float64 accumulation, while native
   Lightkurve reproduces the sequential float32 reduction of the original FITS
   pixels. The application's `sap.centroidCol`, `sap.centroidRow`, and
   `sap.fluxError` also differ. Matching only selected pixels is insufficient.
2. **SFF has an independent numerical gap:** supplying the TypeScript corrector
   with the exact native `flux`, `fluxError`, `centroidCol`, and `centroidRow`
   still fails exact parity (`sffWithIdenticalNativeInputs.exact=false`). For K2
   TPF input the maximum difference is about 457.62 e⁻/s; for Kepler TPF it is
   about 0.00902 e⁻/s. This isolates a correction-stage problem beyond SAP input
   precision. A precise spline/regression stage diagnosis remains necessary.
3. **PLD masks match, output does not:** the default `pld.aperturePixels`,
   `pld.pldPixels`, and `pld.backgroundPixels` agree for all four pixel sources.
   The TESS differences are small but fail exact equality, and the K2 difference
   is substantial. Next isolate source-error precision, PCA bases, priors, and
   regression coefficients. This investigation does not establish a single root
   cause for the PLD differences.
4. **Failure semantics differ:** 12 SAP cases return all-NaN flux in Lightkurve
   while the worker raises `Warning: aperture mask contains zero pixels.`;
   48 SFF cases fail in the app with `Centroids contain NaN values.` while
   Lightkurve returns arrays. On the opposite side, some SFF cases run in the app
   while Lightkurve raises for zero/negative uncertainties, insufficient spline
   degrees of freedom, or an internal breakpoint/window `IndexError`. Their
   exact configs and exceptions are saved in `results[]`.

These findings do not justify loosening tolerances or promoting approximate
agreement to a parity pass. Existing tolerant PLD tests remain useful regression
tests but make a different claim.

## Reproduction

From the repository root, with Bun and the API Python environment available:

```sh
# Existing cache: no network, no searches, no repeated downloads.
bun run parity:lightkurve --suite smoke
bun run parity:lightkurve

# Fresh checkout/cache: explicitly allow only missing product downloads.
bun run parity:lightkurve --download

# Reuse an existing download instead of fetching it.
bun run parity:lightkurve --download --import kepler-tpf=/absolute/path/file.fits.gz

# Run the current worker; preserve the committed historical baseline unchanged.
bun run parity:lightkurve --report docs/lightkurve-worker-after-fixes.json

# Enumerate a user-defined full finite Cartesian grid.
bun run parity:lightkurve --domains scripts/lightkurve-parity/domains.example.json

# Test finite-time raw inputs or a different cadence cap.
bun run parity:lightkurve --selection raw --suite smoke
bun run parity:lightkurve --cadences 1024 --suite smoke

# Harness contracts, then existing web regression tests.
bun test apps/web/tests/lightkurve-workflow-parity.test.ts
bun test apps/web/tests
```

The comparison command exits **1** while strict mismatches or errors remain,
including explicitly deferred frontend contracts. A nonzero comparison result
does not mean a harness unit test failed. Ordinary Bun harness tests should pass.
See the [current results](lightkurve-parity-closure.md) for numerical fixes and
verified skips. The command exits 0 only when
every supported enumerated case produces exactly matching arrays; unsupported
source/method combinations remain explicitly recorded and are exempt.

Individual phases are also available:

```sh
uv run --locked --project apps/api python scripts/lightkurve-parity/prepare.py
bun scripts/lightkurve-parity/run.ts plan --suite workflows
uv run --locked --project apps/api python scripts/lightkurve-parity/reference.py
bun scripts/lightkurve-parity/run.ts compare --suite workflows
```

`--cache DIR` isolates another run. Oracle references are checkpointed per
`input SHA-256 + config + Python/package/source environment`; unchanged cases are
reused. Application extraction is rerun rather than cached across source edits.
The report's `applicationSourceHashes` records the TypeScript implementation
tested. The comparison aborts if those files change during its run. Each worker
and oracle case has a 30-second time limit.

Cache layout:

```text
.cache/lightkurve-parity/
  raw/                         # Once-downloaded/imported FITS files and receipts
  inputs/                      # Shared selected FITS files and originalRows receipts
  datasets.json                # Prepared source descriptions and hashes
  references/<sha256>.json     # Native upstream time/flux/fluxError or exception
  smoke/plan.json              # Independent default configs
  workflows/plan.json          # Every enumerated config and UI validation result
  workflows/reference-index.json
  workflows/actual/<case>.json # Worker flux/fluxError or exception
  workflows/report.json        # Full comparison evidence (default output path)
  diagnostic-inputs.json       # Native inputs for isolated correction probes
```

The saved environment is Lightkurve 2.6.0, NumPy 2.5.5, SciPy 1.18.1, Astropy
8.0.3, Patsy 1.0.3, fbpca 1.0, and Bun 1.3.11 on macOS arm64. Python and
TypeScript source hashes are saved with the report. Other BLAS/runtime versions
may change floating-point results; rerun and inspect their saved environment
instead of assuming this numerical evidence transfers unchanged.
