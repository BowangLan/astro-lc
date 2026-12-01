# PRF Kepler Powell investigation

Case: `manifest.cases[id="prf-kepler-powell8"]`, eight real Kepler frames,
shared prepared inputs and priors, one star, fitted background, fixed focus/motion,
Poisson posterior, `options.max_iter = 50`, `options.tol = 0.0001`.

**Final exact validation: mismatch.** Confirmed optimizer, initialization, prior,
and intermediate-dtype parity defects are corrected. Seven flux values still
have floating-point differences; native flux uncertainties are unavailable.
Neither difference is suppressed.

## Inputs and installed reference

Reused `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json` and its
`datasets[id="kepler-prf-8"].path` (`datasets/kepler-prf-8.json`), SHA-256
`b5a6c47a89b8d15395dcc04b1625314f49491907421631401bc4a92bfc8aa626`.
No downloads, manifest changes, adapter changes, or scientific inputs/reports are
part of the commit. The saved manifest's note about unconditional TypeScript warm
starts describes the old implementation; warm starts are now explicitly opt-in.

Examined actual installed code under
`/Users/bowanglan/dev/astro-lc/apps/api/.venv/lib/python3.12/site-packages/`:
Lightkurve 2.6.0, oktopus 0.1.2, NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3.
The native adapter redirects only calibration reads to resident source-dtype
arrays; `KeplerPRF`, `TPFModel`, and `TPFModel.fit` remain upstream implementations.

Relevant pinned sources:

- [Lightkurve KeplerPRF construction/evaluation](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/prfmodel.py).
- [Lightkurve TPFModel priors, prediction, fit, and unavailable uncertainties](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/tpfmodel.py).
- [TargetPixelFile PRF extraction and units](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py).
- [oktopus priors](https://github.com/mirca/oktopus/blob/0608ef58c3e43e05cff2b0fb283a159aea76eef1/oktopus/prior.py) and [likelihood](https://github.com/mirca/oktopus/blob/0608ef58c3e43e05cff2b0fb283a159aea76eef1/oktopus/likelihood.py).
  The pinned `prior.py` is byte-identical to the installed file.
- [SciPy Powell, bracket, and Brent](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/optimize/_optimize.py) and [RectBivariateSpline/regrid wrapper](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_fitpack2.py).
- [NumPy pairwise summation](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/umath/loops_utils.h.src).

Adapted code includes pinned source headers. Lightkurve's MIT license is retained;
`OKTOPUS-LICENSE` and `SCIPY-LICENSE` preserve the added upstream notices.
NumPy summation reuses the already attributed `sap-numerics.ts::pairwiseSum`
and its existing `NUMPY-LICENSE` without changing that shared module.

## Confirmed defects and fixes

### Powell was a different numerical algorithm

`prf-optimizer.ts::minimizePowell` previously scaled its initial directions using
prior widths, used a custom bracket, passed a tightly clamped line tolerance,
required relative parameter movement for convergence, and stored an unscaled
replacement direction. Those choices differ from the native unbounded SciPy
Powell algorithm invoked by `TPFModel.fit`; they materially change its finite
convergence point. The case is iteration-limited, not a SciPy bounds-constrained
minimization: the uniform prior defines feasibility through the posterior.

The port now uses unit directions, SciPy's `(0, 1)` bracketing and Brent constants,
`100 * xtol` for scalar searches, the relative objective-reduction `ftol` stopping
rule, and the actual line-search displacement for direction replacement.
`TpfModel.fit` still accepts `maxIter` and `tol`; `initialSteps` only affects
Nelder-Mead. A fit hitting the iteration limit reports `converged = false`.

The original saved report's `results[0].validationOutput.fields.flux[0]` was
`61605.38296925824`, versus native `results[1].validationOutput.fields.flux[0] =
61610.538648490656`. With Powell/prior fixes alone, that TypeScript value became
`61610.54207290779`. That diagnostic run retained warm starts, which still caused
large differences in later cadences.

### Every native fit starts from prior means

`TPFModel.fit` calls `get_initial_guesses()` for each cadence. TypeScript
`PrfPhotometry.run` and `extractPrfLightCurve` previously reused the preceding
fit whenever its objective was better than the prior initialization. Even with
correct Powell semantics, that changes finite-tolerance flux estimates and makes
results depend on the requested cadence order.

Both sequence APIs now initialize from the priors by default. Existing warm-start
functionality is available explicitly through `PrfPhotometry.run`'s
`options.warmStart` or extraction's `PrfOptions.warm_start`. The lower-level
`TpfFitOptions.warmStart` remains an explicit initial-vector option.

### Prior costs and intermediate dtypes

- `oktopus.GaussianPrior.evaluate` returns `(value - mean)^2 / (2 * variance)`;
  it omits the normalization constant previously added by `evaluatePrior`.
  Constants matter to Powell's relative objective stopping test even when they
  do not change the mathematical MAP optimum.
- `oktopus.UniformPrior.evaluate` accepts its lower bound and excludes its upper
  bound. `evaluatePrior` now does the same for nondegenerate intervals. The
  library's existing fixed-parameter convention for zero-width priors remains.
- `KeplerPRF._prepare_prf` constructs float32 header-coordinate arrays and a
  float32 weighted PRF accumulator. NumPy scalar promotion, per-HDU division and
  accumulation, contiguous pairwise normalization, and CDELT multiplication all
  preserve intermediate float32 arithmetic. `KeplerPrfModel` now preserves those
  stages before float64 spline construction. The resulting
  `KeplerPrfModel.supersampledPrf` matches **all 302,500 elements** of native
  `KeplerPRF.supersampled_prf` exactly on this real calibration.
- `pixelFrames.values` and `pixelFrames.background` are both float32 for this
  dataset. Native `flux + background` therefore produces a float32 image.
  Extraction now preserves that addition dtype before promoting into its fit
  buffer. Mixed/float64 operands retain double precision.
- `poissonNegativeLogLikelihood` now uses the same contiguous pairwise reduction
  as NumPy's `nansum`, with zero terms at missing observations. Its valid-pixel
  expression remains `model - data * log(model)`. Existing rejection of
  nonpositive/nonfinite predictions is retained; those guards do not activate
  on this case's native evaluation trace.

These are intermediate arithmetic corrections, not rounding of fit outputs.
Application algorithms remain frontend TypeScript, with no native subprocesses
or fixture answers.

## Model, convergence, units, and residual evidence

The model construction agrees: source-coordinate stamp, inverse-distance
calibration weighting, not-a-knot bicubic interpolation, additive uniform
background, unit focus, zero rotation, and POS_CORR shifts. A fixed motion fit
still applies its prior means: for cadence zero, both implementations use
`initial.motion.shift_col = -0.0018170671537518501` and
`initial.motion.shift_row = -0.00434828782454133`, where `initial` is the
`TPFModelParameters` returned by native `model.get_initial_guesses()` or by
TypeScript `model.getInitialGuesses(posCorr1, posCorr2)`. They do not fit those shifts.

Native first-cadence optimizer initialization, saved as supplemental
`nativeFits[0].initial` from `model.get_initial_guesses().to_array()` and passed
to `scipy.optimize.minimize(x0=...)`, is
`[854.5713257430866, 1041.7079268527773, 66149.41357421875, 193.4761962890625]`
(column, row, star flux, background flux). Native `model.logp_prior(initial)`
and TypeScript `model.logpPrior(initial)` both equal `11.640348148252997`.
Native initial Poisson likelihood and TypeScript
`poissonNegativeLogLikelihood(frame, model.predict(initial))` both equal
`-514710.6953305849` after the corrections.

Native `KeplerTargetPixelFile.extract_prf_photometry` passes
`self.flux + self.flux_bkg` into the model. Astropy exposes these Kepler rates in
e-/s; the prepared arrays preserve their float32 values. Both providers apply
Poisson fitting to those numerical rates, following the experimental upstream
API. Neither multiplies by exposure time nor converts to electron counts. There
is no scale/unit adapter defect to correct.

The remaining interpolation paths are numerically different: TypeScript
`BivariateCubicSpline` solves separable banded collocation systems with LU;
SciPy `RectBivariateSpline` calls its `regrid` implementation. At identical
initial parameters, TypeScript `TpfModel.predict` differs from native
`TPFModel.predict` at 16/63 pixels, with maximum absolute difference
`1.0913936421275139e-11`, despite identical calibrated PRF arrays. Both implement
the same interpolating spline mathematically; this investigation does not replace
the entire spline solver to reproduce SciPy's operation order.

Evaluating the corrected TypeScript posterior on **each recorded native
first-cadence trial vector** gives maximum absolute objective difference
`1.1641532182693481e-10`. The first differing vector is native evaluation index 5:
`[854.9532917430867, 1041.7079268527773, 66149.41357421875, 193.4761962890625]`.
Native objective is `-479004.94629252306`; TypeScript is
`-479004.94629252295`. This includes spline and logarithm/arithmetic effects;
their individual final-fit contributions were not separated. Small objective
perturbations change parabolic interpolation steps, particularly along the
shallow unscaled flux direction, so the final flux difference can exceed one ULP.

To isolate the optimizer, native `oktopus.loss.minimize` was instrumented to save
its objective inputs/values, and those recorded values were replayed through
TypeScript `minimizePowell` in order. **Every trial vector and final fitted vector
was exact for all eight cadences**, with native evaluation counts
`[79, 79, 78, 78, 78, 78, 78, 77]`; all fits stopped after two outer iterations.
The first normal TypeScript fit also uses 79 evaluations and two iterations.
This supports a remaining floating-point evaluation difference rather than an
unresolved Powell update-rule error. Synthetic tests separately exercise
replacement directions, iteration limits, hard prior walls, and objective offsets.

The ignored supplemental evidence is saved at
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/prf-kepler-powell8-investigation-diagnostics.json`.
Its `supersampledPrf`, `initialPrediction`, `nativeFits`,
`firstObjectiveDifference`, and `powellNativeObjectiveReplay` properties record
the comparisons above. Replaying reference objective values was diagnostic only;
production always evaluates its own model and likelihood.

## Saved validation and unavailable uncertainty

Final report:
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/prf-kepler-powell8-investigation-verified.json`.

- `results[0].provider.id = "typescript"`, `results[0].status = "ok"`,
  `results[0].validation.status = "mismatch"`.
- `results[1].provider.id = "lightkurve"`, `results[1].status = "ok"`,
  `results[1].validation.status = "reference"`.
- `validation[0].status = "mismatch"`; `validationCounts.mismatch = 1` and
  `validationCounts.exact = 0`. The benchmark exits **1**, as required.
- `results[0].validation.differences[0].field = "validationOutput.fields.flux"`
  and `.mismatchCount = 7`. Cadence index 1 is exact. First native value is
  `61610.538648490656`, first TypeScript value is `61610.53717038276`.
  Derived across the eight saved flux pairs, maximum absolute difference is
  `0.0025746880055521615` e-/s (index 2); maximum relative difference is
  `4.1913683108166043e-8`.
- `results[0].validation.differences[1].field = "validationOutput.fields.fluxError"`,
  `.kind = "missing-field"`, `.missingFrom = "reference"`.

`TPFModel.fit` explicitly comments out uncertainty estimation because its gradient
is unfinished. It does not provide native star-flux uncertainties. TypeScript's
`TpfModel.estimateStarFluxError` provides an additional conditional Fisher estimate,
saved in `results[0].validationOutput.fields.fluxError`. Its first value is
`255.46949958610625`. That estimate is retained; it is not represented as a native
capability or a marginal posterior uncertainty. No native value is manufactured,
and the missing-field comparison remains active.

## Reproduction and checks

From this checkout, run both providers against the unchanged shared manifest:

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv \
  bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case prf-kepler-powell8 --warmup 0 --samples 1 --min-sample-ms 1 \
  --max-batch-iterations 1 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/prf-kepler-powell8-investigation-verified.json
```

Checks completed successfully:

```sh
bun test apps/web/tests/prf.test.ts
# 10 tests, 205 assertions; synthetic inputs only.
apps/web/node_modules/.bin/tsc --noEmit -p apps/web/tsconfig.json
node_modules/.bin/oxlint apps/web/src/lib/photometry/prf apps/web/tests/prf.test.ts
node_modules/.bin/oxfmt --check apps/web/src/lib/photometry/prf apps/web/tests/prf.test.ts
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv bun run benchmark:astro:test
# Benchmark TypeScript compile, 8 Bun tests, 29 Python tests.
```

Existing synthetic recovery tests now request `tol = 1e-8` explicitly: their tight
recovery assertions need a tight native-compatible stopping threshold. The actual
benchmark retains its original `tol = 0.0001`; no comparison tolerance is changed.
