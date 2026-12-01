# TESS flatten window301 investigation

## Outcome

The exact comparison **still reports `mismatch`**. Both providers complete with
`results[].status: "ok"`; no output is unavailable. The final report's
`validation[0].status` and TypeScript `results[].validation.status` are both
`"mismatch"`; `validationCounts` is `{exact: 0, mismatch: 1, unavailable: 0,
not-compared: 0}`. This is not an exact-parity pass.

No further production code change is justified. Commit `a2abd0f` already aligned
signed `fluxError` scaling and SciPy 1.18.1's de Boor linear interpolation order
in `apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts`. With those fixes
in place, every discrete algorithmic decision in `flatten-tess-window301`
matches installed Lightkurve **2.6.0** identically: global clipping, gap cuts,
segment-length checks (all segments exceed 301 samples; no median fallback is
triggered), per-iteration residual clipping masks, and anchor indices. Holding
native fitted values and anchors fixed, TypeScript's interpolation and final
divisions reproduce all 4,096 rows of `validationOutput.fields.trend`,
`validationOutput.fields.flux`, and `validationOutput.fields.fluxError` with
zero mismatches.

The remaining disagreement is floating-point implementation precision in the
Savitzky–Golay polynomial fit and convolution, dominated by installed SciPy
1.18.1's unscaled `savgol_coeffs(301, 2)` least-squares solve rather than a
TypeScript algorithmic defect:

- SciPy's `savgol_coeffs(301, 2)` forms an unscaled Vandermonde matrix
  `A[k, j] = (150 - j)^k` and solves it with LAPACK GELSD, yielding a
  coefficient-sum excess of `+2.1833413847488145e-12` and a maximum coefficient
  error of `1.6315343501213018e-14` relative to the exact rational degree-2
  Savitzky–Golay weights. Multiplied by the roughly `23,100` flux baseline, that
  excess shifts every interior native trend sample upward by `+5.03e-8` to
  `+5.06e-8` (~14× larger than `flatten-tess-window101`'s `~3.54e-9` because the
  unscaled Vandermonde condition number grows with half-window squared).
- TypeScript's scaled, centered normal-equation solve achieves a maximum
  coefficient error of `9.92036077348631e-18` (~1,645× smaller) and a
  coefficient sum of `0.9999999999999999` (deficit `6.591949208711867e-17`). At
  the maximum-difference row (`699`), a 70-digit `Decimal` reference evaluation
  shows TypeScript error `-3.732927306872077e-11` versus native SciPy error
  `+5.0566955933577004e-8`. Degrading TypeScript's better-conditioned solver
  solely to reproduce SciPy's unscaled least-squares error is not justified.

The comparison contract, benchmark adapters, inputs, and production
`flatten-lightcurve.ts` implementation are unchanged on this branch. No
rounding, tolerance, missing-column substitution, or fixture-specific path was
introduced. Production remains frontend TypeScript.

## Inputs and installed source

The unchanged manifest is
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json`.
Its `cases[]` entry with `id: "flatten-tess-window301"` has
`options: {windowLength: 301, polyorder: 2, breakTolerance: 5, iterations: 3,
sigma: 3}` and `datasetId: "tess-curve-4096"`. The corresponding
`datasets[].sha256` is
`c7990cdc4ec9a5713e3d71e1decb45a8e4bf19bc12ba291bf541e65ab55fd6a2`.

Inspected the actual installed Lightkurve **2.6.0**, NumPy **2.5.5**, SciPy
**1.18.1**, and Astropy **8.0.3** under
`/Users/bowanglan/dev/astro-lc/apps/api/.venv/lib/python3.12/site-packages`:

- [Lightkurve `LightCurve.flatten`](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py):
  global clipping, gap segmentation, short-segment median fallback
  (`np.any([window_length > (h - l), (h - l) < break_tolerance])`), residual
  clipping (`< std * sigma + 1e-14`), interpolation, and final divisions.
- [SciPy Savitzky–Golay implementation](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/signal/_savitzky_golay.py)
  and [polynomial utilities](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/signal/_polyutils.py):
  `savgol_coeffs` solves the unscaled Vandermonde system via
  `scipy.linalg.lstsq` (default GELSD); `_fit_edges_polyfit` fits each 301-point
  edge window using a column-scaled uncentered Vandermonde matrix (`x = 0..300`)
  and evaluates the outer 150 points via Horner's method (`_polyutils.polyval`).
- [SciPy interpolation](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_interpolate.py):
  `interp1d._call_linear` evaluates
  `((x - x_lo)/(x_hi - x_lo))*y_hi + ((x_hi - x)/(x_hi - x_lo))*y_lo`, which
  `flattenLightCurve` already matches.
- [SciPy native convolution](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/ndimage/src/ni_filters.c):
  `convolve1d` reverses the coefficient vector before calling `NI_Correlate1D`,
  which uses its symmetric-kernel accumulation branch for these coefficients.
- [NumPy variance reduction](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/_methods.py)
  and [pairwise summation](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/umath/loops_utils.h.src):
  NumPy sums before division with pairwise reductions, whereas TypeScript
  divides each term before sequential summation.

There is no dtype adapter defect: saved dataset `time.dtype` is `"float64"`, and
`flux.dtype` and `fluxError.dtype` are `"float32"` with their exact values
encoded in JSON. Both native `lightcurve(data)` (confirmed by native trace
`dtypes: {time: "float64", flux: "float64", fluxError: "float64"}`) and
TypeScript `curveInput(data)` promote `flux` and `fluxError` to float64 before
flattening.

## First divergences and intermediate evidence

Ignored local traces preserve every intermediate value for `flatten-tess-window301`:

- `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window301-investigation-ts-trace.json`
- `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window301-investigation-native-trace.json`

Both traces record `verifiedAgainstProduction: true`: the TypeScript trace was
checked element-for-element with `Object.is` against production
`flattenLightCurve`, and the native trace was checked element-for-element with
`np.array_equal` against `lc.flatten(window_length=301, return_trend=True)`.

### Global clipping, segmentation, and residual clipping

The first differing arithmetic value is `global.std`, before any polynomial fit:
native and TypeScript both obtain `global.center = 23130.6650390625` and
`global.mean = 23126.130387306213`, while native `global.std` is
`52.28496075337068` and TypeScript `global.std` is `52.28496075337016`. This
reduction-order roundoff does not alter `global.rows`: both retain the exact
same 4,076 rows.

Both traces have identical `iterations[i].rows`, `iterations[i].cuts`, and
`iterations[i].anchors` at all three iterations (indices below are in
retained-row space):

| `i` | `iterations[i].rows.length` | `iterations[i].cuts` | Segment lengths   | `iterations[i].anchors.length` | Native `iterations[i].std` | TS `iterations[i].std` | Min threshold margin (native) |
| --- | --------------------------: | -------------------- | ----------------- | -----------------------------: | -------------------------: | ---------------------: | ----------------------------: |
| 0   |                        4076 | [2051, 3623]         | [2051, 1572, 453] |                           4048 |          20.54660504203097 |     20.546605042149388 |            0.4499413248396422 |
| 1   |                        4048 | [2035, 3598]         | [2035, 1563, 450] |                           4031 |         19.316502034921523 |     19.316502035033743 |           0.06387113898295382 |
| 2   |                        4031 | [2029, 3584]         | [2029, 1555, 447] |                           4025 |         18.950676946889963 |     18.950676947049143 |          0.011027182761893073 |

The smallest segment across all iterations has length 447, exceeding both
`windowLength = 301` and `breakTolerance = 5`, so no median fallback is
triggered. The fallback predicate itself (`size < window || size < breakTolerance`)
matches Lightkurve's `np.any([window_length > (h - l), (h - l) < break_tolerance])`.
The clipping threshold difference between native and TypeScript is at most
`4.775344564222905e-10` (iteration 2), seven orders of magnitude smaller than
the closest residual's margin (`0.011027182761893073`).

### Interpolation and final division isolation

Holding native `iterations[2].fitted` and `iterations[2].anchors` fixed,
TypeScript's de Boor linear interpolation reproduces native
`iterations[2].trend` (and saved `validationOutput.fields.trend`) at **all
4,096 of 4,096 rows (0 mismatches)**. Holding native
`validationOutput.fields.trend` fixed, TypeScript's final divisions
(`flux / trend` and `fluxError / trend`) reproduce native
`validationOutput.fields.flux` and `validationOutput.fields.fluxError` at **all
4,096 of 4,096 rows (0 mismatches)**.

### Interior coefficients and convolution (dominant source)

For the centered window (`windowLength = 301`, `polyorder = 2`, half-window
`m = 150`), native trace `coefficients` is `savgol_coeffs(301, 2)` and
TypeScript trace `coefficients["301:2:150"]` is its centered, scaled
normal-equation projection. Comparing both against the exact rational degree-2
Savitzky–Golay weights computed in 70-digit `Decimal`:

| Derived value, with exact source                       |                  Native |             TypeScript | Exact 70-digit `Decimal` |
| ------------------------------------------------------ | ----------------------: | ---------------------: | -----------------------: |
| `coefficients[0]` / `coefficients["301:2:150"][0]`     |   -0.004901154567294586 |   -0.00490115456728398 | -0.004901154567283971... |
| `coefficients[150]` / `coefficients["301:2:150"][150]` |    0.007475220571774043 |   0.007475220571757732 |  0.007475220571757728... |
| Max absolute error vs exact rational weights           |  1.6315343501213018e-14 |   9.92036077348631e-18 |                        0 |
| Exact `Decimal` sum of the 301 coefficients            |      1.0000000000021834 |     0.9999999999999999 |                        1 |
| Sum error (`sum - 1`)                                  | +2.1833413847488145e-12 | -6.591949208711867e-17 |                        0 |

The maximum absolute difference between native and TypeScript coefficients is
`1.6311604844609917e-14`. Because SciPy's `savgol_coeffs` solves the unscaled
matrix `A[k, j] = (150 - j)^k`, its `+2.1833413847488145e-12` coefficient-sum
excess shifts every interior sample upward by `+5.033143679611385e-8` to
`+5.060428520664573e-8` across all 3,131 interior samples on iteration 2 (0 of
3,131 interior samples match bit-for-bit). At the maximum-difference row
(`validationOutput.fields.trend[699]`, corresponding to iteration 2 segment 0
sample `j = 687`), a 70-digit `Decimal` evaluation gives
`23157.085146859984019...`:

- Native `trend[699]`: `23157.08514691055` (error `+5.0566955933577004e-8`)
- TypeScript `trend[699]`: `23157.085146859947` (error `-3.732927306872077e-11`)

Convolution accumulation order is separately observable when **holding native
coefficients fixed**. On iteration 0, segment 0's 1,751 full-window interior
samples (`150 <= j < 1901`) compared against `scipy.ndimage.convolve1d`:

- Forward scalar dot accumulation with reversed native coefficients differs at
  1,581 of 1,751 samples, maximum absolute difference `5.820766091346741e-11`.
- Reproducing `NI_Correlate1D`'s symmetric-kernel order (center product followed
  by outer-to-inner paired samples using reversed native coefficients) reduces
  this to 89 of 1,751 samples, maximum absolute difference
  `3.637978807091713e-12` (1 float64 ULP).
- TypeScript coefficients with forward accumulation differ at all 1,751 of 1,751
  samples, maximum absolute difference `5.0597009249031544e-8`.

### Edge polynomials and first mismatch at index 0

Each segment has 150 left-edge and 150 right-edge samples (900 edge samples per
iteration across the three segments). On iteration 2, 819 of 900 edge samples
differ and 81 match bit-for-bit, with maximum absolute difference
`5.4569682106375694e-11` — roughly three orders of magnitude smaller than the
interior difference. All 82 exact matches in final
`validationOutput.fields.trend` occur in edge regions (81 retained edge samples
and 1 clipped row interpolated inside an edge region). At 24 additional edge
rows where `trend` differs by at most `3.637978807091713e-12`, `flux[i] / trend[i]`
still rounds to the same float64 value on both sides, explaining why
`validationOutput.fields.flux` has 3,990 mismatches versus 4,014 for
`fluxError` and `trend`.

At index 0 (`iterations[2].fitted[0]`, producing final
`validationOutput.fields.trend[0]`):

- Native `iterations[2].edges[0].left` (descending powers):
  `[-0.00016131434932768838, 0.1500039254269329, 23121.60310417521]`
- Native `trend[0]`: `23121.60310417521`
- TypeScript `trend[0]`: `23121.603104175218` (2 float64 ULPs apart)
- 70-digit `Decimal` exact intercept on the same 301 input flux values:
  `23121.60310417520889649194617378175299653570998339850706374899222337362`
  (native error `+1.422734661506539e-12`; TypeScript error
  `+8.698692275689966e-12`).

On iteration 0, segment 0, sample 0, the same pattern holds: native
`iterations[0].fitted[0]` is `23122.139805767936` (error
`-1.5749535165744704e-12`) and TypeScript `iterations[0].fitted[0]` is
`23122.139805767947` (3 float64 ULPs apart, error `+9.338982904700668e-12`).

Across the 71 clipped/interpolated rows on iteration 2 (`4096 - 4025`), 70
differ and 1 matches bit-for-bit, with maximum absolute difference
`5.058245733380318e-8` propagated from surrounding interior anchors.

## Saved validation and reproduction

Original pre-`a2abd0f` report:
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/exact-comparison.json`.
Relative to `exact-comparison.json`, the de Boor interpolation alignment from
`a2abd0f` already updated 19 rows in `validationOutput.fields.trend` and
`validationOutput.fields.fluxError` (and 18 rows in `validationOutput.fields.flux`),
while mismatch counts stayed 3,990 / 4,014 / 4,014 because of polynomial-fit
precision.

Baseline and final verified two-provider reports on `a2abd0f`:

- `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window301-investigation-baseline.json`
- `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window301-investigation-verified.json`

In the verified report, TypeScript `results[].provider.sourceFingerprint` is
`036e4044ad0c325149eb01c4954f888b9fde23ac81c0dac8b37391bdc28f68dd`,
`environment.git.head` is `a2abd0f85befd237e34a35dded43c01e0692b8a8`, and
`environment.git.dirty` is `true` (untracked report document before commit;
production source files are unmodified).

| `validationOutput.fields` path      | Mismatches / length |          Native `[0]` |      TypeScript `[0]` | Derived maximum absolute difference | Derived maximum relative difference |
| ----------------------------------- | ------------------: | --------------------: | --------------------: | ----------------------------------: | ----------------------------------: |
| `validationOutput.fields.flux`      |         3990 / 4096 |    1.0002387352933497 |    1.0002387352933493 |               2.190247982980509e-12 |               2.185520351957771e-12 |
| `validationOutput.fields.fluxError` |         4014 / 4096 | 0.0007637071042843023 | 0.0007637071042843021 |               1.796522999808481e-15 |                2.18555686216833e-12 |
| `validationOutput.fields.trend`     |         4014 / 4096 |     23121.60310417521 |    23121.603104175218 |                5.060428520664573e-8 |              2.1855382047129687e-12 |

All three columns are present with length 4,096. These magnitudes are
descriptive evidence, not tolerances or a passing validation rule.

Run from this checkout, reusing the prepared cache without downloads:

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv \
  bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case flatten-tess-window301 \
  --warmup 0 --samples 1 --min-sample-ms 1 --max-batch-iterations 1 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window301-investigation-verified.json
```

The command exits **1** because exact validation remains mismatched. This is
expected and is not hidden.

## Checks

- `bun test apps/web/tests/flatten-lightcurve.test.ts apps/web/tests/astro-engine.test.ts apps/web/tests/period-analysis.test.ts apps/web/tests/period-analysis-runtime.test.ts`:
  **43 passed**, 0 failed.
- `apps/web/node_modules/.bin/tsc --noEmit -p apps/web/tsconfig.json`: passed.
- `node_modules/.bin/oxlint apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts apps/web/tests/flatten-lightcurve.test.ts`: passed.
- `node_modules/.bin/oxfmt --check docs/benchmark-investigations/flatten-tess-window301.md apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts apps/web/tests/flatten-lightcurve.test.ts`: passed.
- Actual two-provider benchmark above: both timing executions succeeded;
  **scientific validation remains `mismatch`**.
