# CBV Kepler Gaussian-prior investigation

The saved two-provider verification reports **exact** equality for this case.
`results[provider.id="typescript"].validation.status` is `"exact"`,
`results[provider.id="typescript"].validation.differences` is `[]`, and
`validation[caseId="cbv-kepler-gaussian8"].status` is `"exact"`.
Both `validationOutput.fields.flux` and `validationOutput.fields.fluxError`
match at all 469 entries, with the existing zero-tolerance comparison.
Bracketed predicates in this document identify entries by their saved properties.

## Inputs and reproduction

Run from the isolated checkout, reusing the prepared manifest and installed environment:

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv \
  bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case cbv-kepler-gaussian8 --warmup 0 --samples 1 --min-sample-ms 1 \
  --max-batch-iterations 1 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/cbv-kepler-gaussian8-investigation-verified.json
```

The command ran both providers and exited 0. The manifest SHA-256 saved in
`manifest.sha256` is `65e30e1861859edd911911aae35a9011a671a61ca6379d44f019748c36cb33bb`.
The final TypeScript `results[provider.id="typescript"].provider.sourceFingerprint`
is `49c708c77d44f07635312d0697dc9986d86d7d7b146e2edc05dcc645d236fccd`.
The manifest's `cases[id="cbv-kepler-gaussian8"].options.alpha` is `0.0001`;
`options.cbv_indices[0]` selects vectors 1–8, followed by an intercept column.
No normalization or calibration network request is performed.

Local, ignored evidence files (not committed):

- Original report: `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/exact-comparison.json`.
- Reproduced baseline: `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/cbv-kepler-gaussian8-investigation-baseline.json`.
- Final report: `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/cbv-kepler-gaussian8-investigation-verified.json`.
- Installed-native intermediate capture: `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/cbv-kepler-gaussian8-native-trace.json`.
- Intermediate comparison/ablations: `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/cbv-kepler-gaussian8-intermediate-summary.json`.
- Exploratory small synthetic capture: `/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/cbv-kepler-gaussian8-synthetic-trace.json`.

The reports and real scientific inputs remain in the main ignored cache. Only
synthetic oracle expectations are committed under `apps/web/tests/fixtures/`.

## Root cause and first divergence

The baseline reproduced the original 446/469 differing entries in
`results[provider.id="typescript"].validationOutput.fields.flux`.
At index 0, the native value was `52962.845686974004` and TypeScript returned
`52962.84568697401`. `validationOutput.fields.fluxError` was already exact.

The statistical model was the same weighted Gaussian-prior regression. The
implementation differed in finite-precision operation ordering, BLAS reductions,
and the linear solver. These are numerical execution parity defects, rather than
missing CBVs, wrong priors, a different regression objective, or an adapter defect.

Installed `CBVCorrector._correct_initialization()` and
`CotrendingBasisVectors.to_designmatrix()` copy the selected vectors and add a
constant. Neither calls `DesignMatrix.standardize()`. The derived native
`corrector.dmc.X` and TypeScript's logical `columns[col][row]` agree at all
4,221 elements. Native `corrector.dmc.X` is C contiguous; boolean row selection
also yields C-contiguous `X`, with F-contiguous `X.T`.

The prepared dataset saves `flux.dtype` and `fluxError.dtype` as `"float32"`.
The benchmark deliberately promotes both to float64 before calling either CBV
API (`lightcurve(data)` in the native adapter and `curveInput(data)` in the
TypeScript adapter). That conversion preserves the exact represented float32
values; both providers square and divide them in binary64. The saved CBV
`cbvs[0].vectors[k].dtype` values are `"float64"`. Input values, native `e**2`,
and TypeScript `fluxError[row] * fluxError[row]` were exact. No dtype or adapter
change was justified.

Native `RegressionCorrector._fit_coefficients()` evaluates:

```python
A = X.T.dot(X / e[:, None]**2) + np.diag(1 / prior_sigma**2)
B = X.T.dot(y / e**2) + prior_mu / prior_sigma**2
w = np.linalg.solve(A, B)
```

Here native `prior_mu` is zero and every `prior_sigma` is
`median(e) / sqrt(alpha)`; the captured `iterations[0].priorSigma[0]` is
`663.2836818695068`, exactly matching TypeScript's derived `priorSigma`.

The first differing intermediate is the derived weighted design matrix,
before any reduction. The captured native
`iterations[0].weightedX[0][4]` is `0.00032051484059189084`.
The old TypeScript expression `columns[4][0] * (1 / variance)` gives
`0.0003205148405918908`; `columns[4][0] / variance` matches native exactly.
The comparison file's `oldWeightedX.count` is 887; `weightedX.count` is 0.
These diagnostic arrays are derived, not changes to the saved dataset.

Additional isolated evidence from the first fit:

- The old `precision` differed from native `iterations[0].A` at 68/81 elements;
  `oldA.first.index=1` corresponds to `[0][1]`, with TypeScript
  `0.0001937138489960902` versus native `0.00019371384899609032`.
  The old implementation also mirrored a triangle. Native `A` has 64 entries
  unequal to their transposes, with maximum asymmetry `2.1467203015212988e-17`.
  Rounding prevents exact symmetry even though the mathematical form is symmetric.
- The old `target` differed from native `iterations[0].B` at all nine entries.
  The old expression sums `(X / variance) * y` (using a reciprocal); native
  divides `y` before multiplying by `X`. `oldB.first` records
  `0.693878405692459` versus native `0.6938784056837211` at index 0.
- The old coefficients differed at all nine entries: `oldw.first` records
  `562.5663723249043` versus native `iterations[0].coefficients[0]`,
  `562.566372324479`. Even feeding native `A`'s lower triangle and native `B`
  into Cholesky leaves nine coefficient differences
  (`choleskyExactNormal.maxAbs=5.093170329928398e-11`). NumPy uses DGESV/LU,
  rather than Cholesky; `ml-matrix` rejects the full unsymmetric native matrix.
- Holding native coefficients fixed, the old scalar model multiplication still
  differs at 228/469 entries. `oldModelNativeCoeffs.first.index=6` records
  `52876.80501376992` versus native `iterations[0].model[6]`,
  `52876.805013769925`. Thus fixing only the fit cannot yield exact final flux.

For each of the five native iterations, `iterations[i].mask` selects all 469
cadences and the coefficient vector is unchanged. Astropy's sigma clipping
therefore introduces no differing selection in this benchmark. Native
`iterations[0].median` is `52879.01664114007`; the corrected raw model and its
median match exactly before model subtraction and final flux subtraction.

## Fix

`cbv-numerics.ts` now follows the dense native operation graph:

1. Divide the design entries and flux by the binary64 variance in the same places
   as native; compute both precision triangles independently.
2. Accumulate precision products with the existing software `fusedMultiplyAdd()`.
   Use `multiplyDenseColumnMajor()` for `X.T.dot(weightedFlux)` and
   `multiplyDenseRowMajor()` for `X.dot(coefficients)`.
3. Solve the full precision system using the existing `solveDenseLinearSystem()`
   pivoted LU implementation. With uncertainty propagation enabled, derive the
   covariance from that same precision matrix via LU solves.

The final intermediate comparison records `correctedA.count=0`,
`correctedB.count=0`, `correctedw.count=0`, `correctedModel.count=0`,
`productionw.count=0`, `productionModel.count=0`, and `productionMask.count=0`.
No shared SFF/PLD or BLAS/LAPACK module was edited. The CBV ElasticNet coefficient
solver retains its previous implementation; CBV model multiplication now uses the
dense native reduction. All application computation remains TypeScript and works
without Python or native subprocesses.

The LU change also intentionally rejects truly singular unregularized Gaussian
systems, matching native `np.linalg.solve`; the prior implementation silently
used an SVD pseudoinverse. An all-zero CBV with `alpha=0` was checked against
installed Lightkurve, which raises `LinAlgError('Singular matrix')`, and is now a
regression test. Full-rank `alpha=0` remains supported.

## Runtime, sources, and attribution

The saved native `runtimeMetadata` identifies NumPy **2.5.5**, SciPy **1.18.1**,
Astropy **8.0.3**, and NumPy linked against Apple **Accelerate**. The installed
NumPy git revision is `afcbc6d21a88a7b59c5bfe115198e24ed51b3dae`.
The saved provider runtimes are CPython **3.12.8** and Bun **1.3.11**, on macOS
**26.5.2 arm64**. The report's `runtimeMetadata.numpyConfiguration` records
Clang **17.0.0** and NEON/ASIMD support. Thread controls were all 1.

Actual installed source was inspected using `inspect.getsource()`: Lightkurve
CBV initialization/prior setup, design-matrix construction/standardization,
regression/clipping/model construction; NumPy `linalg._linalg.solve` (DGESV
dispatch) and `_core._methods` variance/std reductions; Astropy
`SigmaClip._sigmaclip_noaxis`. SciPy `linalg` was used for a Cholesky ablation;
it is not the solver invoked by native CBV regression. The native regression
calls NumPy directly. Compiled Accelerate internals are not shipped as Python
source; contracted/reduction arithmetic here is supported by isolated native
intermediate comparisons and the repository's existing BLAS closure tests.

Installed-file SHA-256 identifiers saved in the native trace's `sources` mapping:

- `lightkurve/correctors/cbvcorrector.py`: `7e23735fbb02a861ca4e8d486d0af7e329b349957a61d4e6e75ccdd502a07392`.
- `lightkurve/correctors/regressioncorrector.py`: `ce4553a41ce4db87dfb0c23b63ad3f34c043e17f6653a665a5986507ef883812`.
- `numpy/linalg/_linalg.py`: `99ec3bec6f80194741a62407fbcea521a0690577105fe9f3096f156842de76a9`.
- `astropy/stats/sigma_clipping.py`: `ef70c5ceddd23d4576aeaba3bebfd8b905772c0636701dc19a2706e3174e5767`.

Pinned upstream references and licenses:

- [Lightkurve CBVCorrector](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py),
  [RegressionCorrector](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py),
  and [DesignMatrix](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/designmatrix.py):
  MIT, preserved in `apps/web/src/lib/correctors/cbvcorrector/LICENSE`.
- [NumPy dense BLAS dispatch](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c)
  and [solve dispatch](https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/linalg/_linalg.py):
  reference links; no new NumPy source code was copied.
- [LAPACK DGESV](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesv.f)
  and [DGETRS](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgetrs.f):
  reused TypeScript port, with pinned headers and BSD-3-Clause attribution in
  `apps/web/src/lib/numerics/lapack/LAPACK_LICENSE`.

## Regression checks and limits

`cbv-gaussian-parity.test.ts` checks exact native coefficients, centered model,
corrected flux/errors, masks, and input immutability for independent synthetic
73-, 137-, and 257-cadence, eight-vector fits. It covers `alpha=0`, weak and
strong priors, noncontiguous cadence masks, both model GEMV size branches, and
an outlier that is removed during iteration. Its Python fixture generator calls
installed Lightkurve offline; it does not calculate expected answers using the
TypeScript algorithm. These tests use exact assertions with no rounding.

Reproduce synthetic expectations with:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  /Users/bowanglan/dev/astro-lc/apps/api/.venv/bin/python \
  apps/web/tests/fixtures/generate-cbv-gaussian-reference.py
```

No residual differences remain in this benchmark's required scientific fields.
No unavailable outputs or native capability differences apply to this case.
Exact equality is established for this captured runtime and the tested shapes,
not for every platform, BLAS vendor, or CBV configuration.

An exploratory 17-cadence, three-vector synthetic probe (15 selected rows,
4×4 precision matrix) still differs from Accelerate at seven precision entries,
while its `B` and LU solve given native `A`/`B` are exact. The first precision
entry differing is `[0][1]`: TypeScript `-0.3915461976818067` versus native
`-0.39154619768180665`. This isolates a small-matrix GEMM reduction discrepancy;
fixing it requires additional kernel investigation outside this eight-vector
case. That probe is not claimed as passing and is not included in the exact
synthetic fixture set. General sigma-clipping boundary arithmetic and stochastic
`propagate_errors=true` parity also remain outside this benchmark, whose native
clipping mask is constant and whose error propagation is disabled. Existing CBV
uncertainty tests verify finite/reproducible errors, not exact native Monte Carlo
samples. One timing sample is sufficient for validation, not a performance claim.

Completed checks:

```sh
bun test apps/web/tests/cbv.test.ts apps/web/tests/cbv-gaussian-parity.test.ts \
  apps/web/tests/lapack-solve-closure.test.ts apps/web/tests/regression-closure.test.ts
# 32 passed, 0 failed; 527 assertions
bun run --cwd apps/web typecheck
# passed
node_modules/.bin/oxlint apps/web/src/lib/correctors/cbvcorrector/cbv-numerics.ts \
  apps/web/tests/cbv-gaussian-parity.test.ts
# passed
node_modules/.bin/oxfmt --check apps/web/src/lib/correctors/cbvcorrector/cbv-numerics.ts \
  apps/web/tests/cbv-gaussian-parity.test.ts apps/web/tests/fixtures/cbv-gaussian-reference.json \
  docs/benchmark-investigations/cbv-kepler-gaussian8.md
# passed
```
