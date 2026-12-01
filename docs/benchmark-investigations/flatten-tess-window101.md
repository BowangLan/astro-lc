# TESS flatten window101 investigation

## Outcome

The exact comparison **still reports `mismatch`**. Both providers complete with
`results[].status: "ok"`; no output is unavailable. The final report's
`validation[0].status` and TypeScript `results[].validation.status` are both
`"mismatch"`; `validationCounts` is `{exact: 0, mismatch: 1, unavailable: 0,
not-compared: 0}`. This is not an exact-parity pass.

The window101 disagreement is floating-point implementation precision, not a
change in clipping decisions, segmentation, polynomial degree, or scientific
normalization. Two independently confirmed general parity defects were corrected:

- `flattenLightCurve(...).curve.fluxError[i]` now divides `input.fluxError[i]`
  by the signed `trend[i]`, matching `LightCurve.flatten`. Previously it divided
  by `Math.abs(trend[i])`. A negative constant baseline demonstrates the defect
  without polynomial fitting or tolerance comparisons. This case has positive
  trends, so this fix does not change its output.
- `flattenLightCurve(...).trend[i]` now evaluates the two de Boor interpolation
  weights in the order used by the installed SciPy `interp1d._call_linear`,
  including during extrapolation. Previously it used
  `left + fraction * (right - left)`. Both formulas are mathematically equivalent,
  but their floating-point evaluation differs. With native fitted samples held
  fixed, the old formula differs at 25 of 4,096 rows (maximum absolute difference
  `3.637978807091713e-12`); the new formula matches all 4,096 exactly.

The comparison contract, benchmark adapters, inputs, and polynomial solver are
unchanged. No rounding, tolerance, missing-column substitution, or fixture-specific
algorithm path was introduced. Production remains frontend TypeScript.

## Inputs and installed source

The unchanged manifest is
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json`.
Its `cases[]` entry with `id: "flatten-tess-window101"` has
`options: {windowLength: 101, polyorder: 2, breakTolerance: 5, iterations: 3,
sigma: 3}` and `datasetId: "tess-curve-4096"`. The corresponding
`datasets[].sha256` is
`c7990cdc4ec9a5713e3d71e1decb45a8e4bf19bc12ba291bf541e65ab55fd6a2`.

Inspected the actual installed Lightkurve **2.6.0**, NumPy **2.5.5**, SciPy
**1.18.1**, and Astropy **8.0.3** under
`/Users/bowanglan/dev/astro-lc/apps/api/.venv/lib/python3.12/site-packages`:

- [Lightkurve `LightCurve.flatten`](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py): global clipping,
  segment selection, residual clipping, interpolation, and both divisions.
  The existing adjacent `LICENSE` preserves its MIT license.
- [SciPy Savitzky–Golay implementation](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/signal/_savitzky_golay.py)
  and [polynomial utilities](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/signal/_polyutils.py):
  centered convolution coefficients, separately fitted edge polynomials,
  scaled Vandermonde matrices, and `scipy.linalg.lstsq` (default GELSD).
- [SciPy interpolation](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_interpolate.py):
  `interp1d._call_linear` evaluates
  `((x - x_lo)/(x_hi - x_lo))*y_hi + ((x_hi - x)/(x_hi - x_lo))*y_lo`.
  The adapted evaluation has a pinned source header and adjacent `SCIPY-LICENSE`
  preserving SciPy's BSD-3-Clause license. This is the installed 1.18.1 formula;
  older SciPy versions may use a different evaluation order.
- [SciPy native convolution](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/ndimage/src/ni_filters.c):
  `NI_Correlate1D` uses its symmetric-kernel branch for these coefficients.
  `convolve1d` reverses the coefficient vector before calling it.
- [NumPy variance reduction](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/_methods.py)
  and [pairwise summation](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/umath/loops_utils.h.src):
  NumPy sums before division and uses pairwise reductions. TypeScript currently
  divides each term before sequential summation in its mean/variance reductions.
- `astropy/units/quantity.py:Quantity.__array_ufunc__` dispatches the quantity
  arithmetic to NumPy. The native `LightCurve.flatten` trend buffer is a float64
  `Quantity`, and its final `flux`/`flux_err` divisions are float64 operations.

There is no dtype adapter defect for this case: saved dataset `flux.dtype` and
`fluxError.dtype` are `"float32"`, with their exactly represented values encoded
in `flux.values` and `fluxError.values`. Native provider `lightcurve(data)`
explicitly promotes both to float64. TypeScript provider `curveInput(data)` also
promotes both to `Float64Array`. Native `lc.time.value.dtype`, `lc.flux.dtype`,
`lc.flux_err.dtype`, the Savitzky–Golay result, and TypeScript arithmetic are all
float64. This promotion is consistent on both sides and was not changed.

## First divergences and intermediate evidence

Temporary trace copies preserve the unmodified baseline's intermediate values in:

- `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window101-investigation-ts-trace.json`
- `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window101-investigation-native-trace.json`

The TypeScript trace records `global`, `coefficients`, and per-iteration `rows`,
`cuts`, `fitted`, `residuals`, `mean`, `std`, `anchors`, and `trend` directly from a
temporary copy of this checkout's original function. The native trace reproduces
installed `LightCurve.flatten` using the same native provider input constructor;
its final `iterations[2].trend` was checked element-for-element against the actual
`lc.flatten(return_trend=True)` result: all 4,096 match. These traces and scientific
inputs are ignored local evidence and are not committed.

### Global clipping and segmentation

The first differing arithmetic result is `global.std`, **before** any polynomial
fitting. Native `global.center` and TypeScript `global.center` both equal
`23130.6650390625`; native `global.mean` and TypeScript `global.mean` both equal
`23126.130387306213`. Native `global.std` is `52.28496075337068`; TypeScript
`global.std` is `52.28496075337016`. This is reduction-order roundoff and does not
change any entry in `global.rows`: both retain exactly 4,076 rows.

Both traces have identical `iterations[i].rows`, `iterations[i].cuts`, and
`iterations[i].anchors` at every iteration (indices below are in retained-row
space, not original FITS-row indices):

| `i` | `iterations[i].rows.length` | `iterations[i].cuts` | `iterations[i].anchors.length` | Native `iterations[i].std` | TS `iterations[i].std` |
| --- | --------------------------: | -------------------- | -----------------------------: | -------------------------: | ---------------------: |
| 0   |                        4076 | [2051, 3623]         |                           4048 |          19.92953978901962 |     19.929539789013692 |
| 1   |                        4048 | [2037, 3601]         |                           4036 |         18.767415788676054 |     18.767415788669123 |
| 2   |                        4036 | [2034, 3589]         |                           4032 |         18.525253620287486 |     18.525253620280814 |

All segments exceed the 101-sample window. There is no median fallback in this
case, no differing global/repeated outlier mask, and no differing gap decision.
The corrections made here do not feed back into `fitted` or residual clipping, so
these decisions also remain unchanged after the fix.

### First trend value: edge polynomial

Already on iteration zero, native `iterations[0].fitted[0]` is
`23116.098095267167`, while TypeScript `iterations[0].fitted[0]` is
`23116.098095267185` (five float64 ULPs apart). The first 101 retained flux rows
are identical. SciPy fits an edge polynomial using its scaled, uncentered
Vandermonde matrix and GELSD least-squares solve, then evaluates it using Horner's
method. Native `iterations[0].edges[0].polyfit` (descending powers) is:

```text
[-0.0013867515369924285, 0.3461971988727621, 23116.098095267167]
```

At local coordinate zero, the native trend is exactly that polynomial's constant
coefficient. TypeScript instead computes a scaled, centered polynomial projection
by solving a small normal system, then dots its evaluation weights with the input
window. These are the same least-squares polynomial mathematically; they do not
perform the same floating-point operations. A 70-digit Decimal solve on the exact
input values independently gives the intercept
`23116.09809526716699368394863472640810625894114254372324725333755534320`.
The native result is correctly rounded here; the TypeScript error is about
`1.83e-11` at a baseline near `23116`. This establishes a numerical implementation
difference, without evidence of a different fit window or scientific model.

### Interior coefficients and convolution

For the centered fit, native trace `coefficients` is `savgol_coeffs(101, 2)`;
TypeScript trace `coefficients["101:2:50"]` is its independently computed centered
projection. Both solve the same polynomial reproduction constraints. Native uses
minimum-norm least squares on `A[k,j] = (50-j)^k`; TypeScript constructs centered,
scaled basis powers and solves the equivalent normal system.

| Derived value, with exact source                    |                Native |            TypeScript |
| --------------------------------------------------- | --------------------: | --------------------: |
| `coefficients[0]` / `coefficients["101:2:50"][0]`   | -0.014130539267516909 | -0.014130539267518956 |
| `coefficients[50]` / `coefficients["101:2:50"][50]` |     0.022280868863582 |  0.022280868863585365 |
| Sequential sum of those coefficient vectors         |    0.9999999999998477 |    0.9999999999999996 |

The maximum absolute coefficient difference is `3.3653635433950058e-15`.
The native coefficient-sum deficit explains the roughly `3.5e-9` interior trend
difference when multiplied by the roughly `23100` flux baseline. Replacing the
independent solver solely to reproduce this backend's small least-squares error
is not justified; no coefficient correction or normalization was applied.

Convolution order is separately observable, even **holding native coefficients
fixed**. On the first iteration's first segment, compare its 1,951 full-window
interior samples (`50 <= j < 2001`) with actual `scipy.ndimage.convolve1d`:

- TypeScript-style forward dot accumulation with native coefficients differs at
  1,603 samples, maximum absolute difference `2.9103830456733704e-11`.
- Reproducing the C symmetric branch (center product followed by outer-to-inner
  paired samples, using the reversed coefficient vector) reduces this to 130
  samples, maximum absolute difference `7.275957614183426e-12`.
- Original TypeScript coefficients plus its forward accumulation differ at all
  1,951 samples, maximum absolute difference `3.5397533793002367e-9`.

Thus accumulation order contributes independently of the least-squares solve.
The small remaining discrepancy with a source-order scalar reconstruction is
native kernel floating-point behavior; this investigation does not establish a
specific compiler instruction as its cause. An explicit fused-multiply-add
reconstruction did not reproduce the kernel either. The implementation keeps its
portable scalar projection instead of claiming to emulate a compiled native
backend bit-for-bit. No substantive polynomial-model error was established.

## Saved validation and reproduction

Original report:
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/exact-comparison.json`.
This checkout's baseline reproduces its counts and first values exactly in
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window101-investigation-baseline.json`.

Final two-provider report:
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window101-investigation-verified.json`.
Its TypeScript `results[].provider.sourceFingerprint` is
`e0bce0001a587cdf8a04994fab14f7aef8465623047e5b48666d3a8db3729f1e`.
`environment.git.head` records the precommit base `ae0206cc8e0e65a786c45388354303c5c10a9763`
with `environment.git.dirty: true`; the source fingerprint binds the actual edited
production implementation tested before committing.

For all three fields, `results[].validation.differences[].mismatchCount` remains
unchanged from baseline. The corrected interpolation changes 22 saved TypeScript
values in each field, but residual fit precision still prevents exact equality.

| `validationOutput.fields` path      | Mismatches / length |          Native `[0]` |      TypeScript `[0]` | Derived maximum absolute difference |
| ----------------------------------- | ------------------: | --------------------: | --------------------: | ----------------------------------: |
| `validationOutput.fields.flux`      |         4073 / 4096 |    1.0004769382601855 |    1.0004769382601846 |               1.532107773982716e-13 |
| `validationOutput.fields.fluxError` |         4077 / 4096 | 0.0007638889781626227 | 0.0007638889781626221 |              1.2717691483254967e-16 |
| `validationOutput.fields.trend`     |         4077 / 4096 |    23116.098095267167 |    23116.098095267185 |                3.536115400493145e-9 |

The maximum relative difference in `validationOutput.fields.trend` is
`1.5293094901763048e-13`. All columns are present and have length 4,096. These
magnitudes are descriptive evidence, not tolerances or a passing validation rule.

Run from this checkout, reusing the prepared cache without downloads:

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv \
  bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case flatten-tess-window101 \
  --warmup 0 --samples 1 --min-sample-ms 1 --max-batch-iterations 1 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/flatten-tess-window101-investigation-verified.json
```

The command exits **1** because exact validation remains mismatched. This is
expected and is not hidden. No separate window301 report or investigation is
claimed.

## Checks

- `bun test apps/web/tests/flatten-lightcurve.test.ts apps/web/tests/astro-engine.test.ts apps/web/tests/period-analysis.test.ts apps/web/tests/period-analysis-runtime.test.ts`:
  **43 passed**, 0 failed. Includes the existing native-reference trends for
  flares/transits/gaps/final-iteration clipping and two added exact synthetic
  regressions for signed uncertainties and short-segment edge extrapolation.
- `apps/web/node_modules/.bin/tsc --noEmit -p apps/web/tsconfig.json`: passed.
- `node_modules/.bin/oxlint apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts apps/web/tests/flatten-lightcurve.test.ts`: passed.
- `node_modules/.bin/oxfmt --check apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts apps/web/tests/flatten-lightcurve.test.ts`: passed.
- Actual two-provider benchmark above: both timing executions succeeded;
  **scientific validation remains `mismatch`**.
