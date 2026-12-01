# SFF K2 uncertainty parity

## Finding

Baseline `7dd04fb` reproduces the original mismatch: the TypeScript result's
`validationOutput.fields.fluxError` differs at all 512 indices; index 0 is
`13.58024647897571` versus native `13.580246262686234`.
`validationOutput.fields.flux` already matches exactly at all 512 indices.

This is a production numerical-order/dtype parity defect, not an adapter defect
or an unavailable output. The prepared dataset's `flux.dtype` and
`fluxError.dtype` are both `float32`; both benchmark adapters preserve them for
SFF. The manifest's `cases[].options` for `id: "sff-k2-windows20"` leaves
`propagate_errors` at its native default `False`. Consequently the native
`SFFCorrector.model_lc.flux_err` is a float64 zero array and RNG does not enter
this calculation. No regression, spline, or SciPy fitting changes are needed.

## Evidence and fix

Inspected the actual installed Lightkurve 2.6.0, NumPy 2.5.5, SciPy 1.18.1,
and Astropy 8.0.3 in `/Users/bowanglan/dev/astro-lc/apps/api/.venv`:

- `lightkurve/lightcurve.py:LightCurve.normalize` divides `lc.flux_err` by
  `np.nanmedian(lc.flux)`, preserving float32 for this input.
- `lightkurve/correctors/regressioncorrector.py:RegressionCorrector.correct`
  evaluates `(self.lc.flux_err ** 2 + self.model_lc.flux_err ** 2) ** 0.5`.
- `astropy/units/quantity.py:Quantity.__array_ufunc__` dispatches the underlying
  array operations to NumPy. The observation variance is therefore rounded to
  float32 **before** addition to the float64 model variance and float64 sqrt.
- `lightkurve/correctors/sffcorrector.py:SFFCorrector.correct` rescales by
  `self.raw_lc.flux.mean()` afterward.

Native intermediate values at cadence 0 (derived from the unchanged input),
where `sff` is the native corrector and `result = sff.correct(...)` is its return:

| Exact source/expression                                                 | Dtype   | Value                       |
| ----------------------------------------------------------------------- | ------- | --------------------------- |
| `sff.raw_lc.flux_err[0].value`                                          | float32 | 13.604125022888184          |
| `np.nanmedian(sff.raw_lc.flux).value`                                   | float32 | 222503.8125                 |
| `sff.lc.flux_err[0].value`                                              | float32 | 0.0000611410869169049       |
| `(sff.lc.flux_err ** 2)[0].value`                                       | float32 | 0.0000000037382323903045744 |
| `sff.model_lc.flux_err[0].value`                                        | float64 | 0                           |
| `((sff.lc.flux_err ** 2 + sff.model_lc.flux_err ** 2) ** 0.5)[0].value` | float64 | 0.00006114108594312481      |
| `sff.raw_lc.flux.mean().value`                                          | float32 | 222113.265625               |
| `result.flux_err[0].value`                                              | float64 | 13.580246262686234          |

The old `Math.hypot(workingErr[i], 0)` returns `workingErr[i]` unchanged, skipping
the float32 square. Multiplication by `rawMean` then produces precisely the old
TypeScript value. Independently evaluating
`np.sqrt((sff.lc.flux_err.value ** 2).astype(np.float64)) * lc.flux.mean().value`
reproduces **every one** of the 512 saved native uncertainty values exactly.

`sffcorrector.ts` now explicitly squares the normalized observation error in its
working dtype, adds the float64 model variance, takes the float64 square root,
and rescales. It also preserves NumPy's normalization promotion when float32
errors are divided by a float64 flux median (confirmed with installed upstream
synthetic inputs). The existing pinned Lightkurve attribution and MIT license
are retained; the header also links the pinned `LightCurve.normalize` source.
No output rounding, tolerance changes, fixture-specific production constants,
adapter changes, or dropped fields are involved.

`sff-source-parity.test.ts` adds exact upstream uncertainty expectations for
synthetic 128-cadence inputs with all four float32/float64 flux/error dtype pairs.
The new test fails against the original implementation and passes after the fix;
it also checks that `input.fluxError` is unchanged.

## Verification

From this checkout, reuse the prepared manifest and installed scientific environment:

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv \
  bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case sff-k2-windows20 --warmup 1 --samples 3 --min-sample-ms 1 \
  --max-batch-iterations 1 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/sff-k2-windows20-investigation-verified.json

bun test apps/web/tests/sff-source-parity.test.ts apps/web/tests/sff.test.ts apps/web/tests/sff-thrusters.test.ts
bun run --cwd apps/web typecheck
bunx oxlint apps/web/src/lib/correctors/sffcorrector/sffcorrector.ts apps/web/tests/sff-source-parity.test.ts
bunx oxfmt --check apps/web/src/lib/correctors/sffcorrector/sffcorrector.ts apps/web/tests/sff-source-parity.test.ts docs/benchmark-investigations/sff-k2-windows20.md
```

The initial reproduction used `--warmup 0 --samples 1` and saved
`sff-k2-windows20-investigation-before.json` in that same ignored runs directory;
its process exit code was 1 and `validationCounts.mismatch` was 1.

The fixed three-sample run exits 0. In its saved report:

- `validation[0].status` is `"exact"`.
- The `results[]` entry whose `provider.id` is `"typescript"` has
  `status: "ok"`, `validation.status: "exact"`, and `validation.differences: []`.
- The native `results[]` entry has `status: "ok"` and
  `validation.status: "reference"`.
- `validationCounts` is
  `{"exact": 1, "mismatch": 0, "unavailable": 0, "not-compared": 0}`.
- Both providers' `validationOutput.fields.flux` and
  `validationOutput.fields.fluxError` match all 512 entries at zero tolerance;
  `validationOutput.fields.fluxError[0]` is `13.580246262686234`.
  The TypeScript `validationOutput.fields.flux` is unchanged from the baseline.

All 25 SFF tests pass, as do web typecheck and scoped lint/format checks.
Scientific inputs and generated benchmark reports remain uncommitted.

## Residual scope

No residual mismatch remains in this case. This result verifies the specified
inputs, options, and installed runtime; it does not establish strict equality
for all SFF inputs, other numerical runtimes, or `propagate_errors=True`.
Existing tests exercise propagated-error reproducibility but do not make a
zero-tolerance native parity claim for its stochastic covariance sampling.
