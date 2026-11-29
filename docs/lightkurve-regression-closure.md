SFF regression exact-array investigation
=======================================

The SFF regression controls cover every one of the 655 successful native SFF configurations in the cached workflow matrix, rather than extrapolating the seven default configurations. The 48 configurations where the application preserves the original cadence grid and Lightkurve removes invalid centroids are recorded separately in `results[].frontendCadenceGridSkip`. Their retained numeric samples are still tested. No data were searched for or downloaded again.

The executable evidence is [lightkurve-regression-closure.json](lightkurve-regression-closure.json). Its `applicationSourceHashes` binds the application sources, `matrixSha256` binds the workflow matrix, and each `results[]` row binds the exact source FITS hash, exported input JSON hash, reference key and reference-file hash, and native trace hash. A changed source, input, native trace, or reference makes the replay fail. Exact numerical equality is used, with corresponding NaNs treated as equal and signed zeros numerically equal. No decimal rounding or tolerance is applied.

The final frozen-source replay records `counts.exactProductionNumerics = 655`, `counts.noDivergence = 607`, `counts.frontendCadenceGridSkips = 48`, and `counts.closedAtLinearSolve = 0`. All 3,247 arrays in `results[].iterationCoefficients[].comparison` are exact. Every `results[].nativeCoefficientReplay.coefficientSubstitutionRequired` is false: the computed production coefficients already equal the diagnostic native coefficients. The 35 entries in `applicationSourceHashes` match the full workflow runner's source domain.

The solver-level corpus contains 479 distinct normal-matrix/target pairs, bound to all 1,310 first/final fits of these 655 cases. [Production LU and pivot checks](lightkurve-all-sff-factor-closure.json) match every tuple exactly. [Forward-solve checks](lightkurve-all-sff-lower-closure.json) do the same. The shared production `solveDenseLinearSystem()` also reproduces every native coefficient array in this corpus. Repeated identical pairs reuse one calculation while preserving each case's input, parameter, reference, and native-trace receipts.

The workflow report's `results[].iterationCoefficients` records actual production coefficients on every iteration. `counts.exactProductionNumerics` counts cases with exact coefficients, masks, models, and final retained flux; `counts.noDivergence` counts those with the same original cadence grid as native. `results[].earliestDivergence` distinguishes `none`, `frontend-cadence-grid`, a remaining `linear-solve` difference, and an unclosed boundary. A frontend-grid exception cannot acquire a fabricated solver explanation.

Fixed numerical causes
----------------------

- Sparse regression forms a float32 reciprocal of the float32 uncertainty variance before multiplying the design matrix. Dense regression divides the design matrix by that variance. `fitRegressionCoefficients(..., sparse)` now preserves those distinct operations; widening the sparse reciprocal had changed the actual regression weights.
- Both native normal-matrix products accumulate with fused multiply-add. `RegressionFit.precision` now matches the native normal matrix exactly. A separately rounded product loses real low-order contributions.
- The dense target vector uses a column-major GEMV output-block reduction. `RegressionFit.target` now uses the shared column-major kernel after applying the native float32 weighted-flux operation and fit mask. Sparse targets accumulate in native nonzero order with fused multiply-add.
- Model multiplication depends on the actual native storage layout. The exhaustive native layout capture found that dense SFF collections and the spline component are row-major, while the dense motion component is column-major. Sparse collections use sorted CSR, and their spline component uses CSC. `multiplyColumns()` dispatches to the corresponding reconstructed generic kernel; its sparse branch contracts nonzero products in sorted column order. No target-specific coefficients, matrices, or outputs are embedded in these algorithms.
- The previous coefficient solve used ml-matrix's LU arithmetic. `fitRegressionCoefficients()` now calls the shared portable LAPACK reconstruction. Its blocked/recursive LU, pivoting, Schur updates, packed dot products, and triangular solves reproduce the native solve's arithmetic. Covariance and Monte Carlo uncertainty helpers remain separate from this coefficient path.

The independent arithmetic fixtures are in `apps/web/tests/regression-closure.test.ts`. Broader generic dense-kernel evidence is in [lightkurve-dense-gemv-closure.json](lightkurve-dense-gemv-closure.json) and [lightkurve-column-gemv-closure.json](lightkurve-column-gemv-closure.json).

Reconstructing the solver
------------------------

`results[].firstFit` tests the real application design matrix, normalized flux and errors, priors, normal matrix, target vector, and fitted coefficients. `results[].lastFit` checks the final fit. A temporary instrumented copy also supplies native coefficients immediately after each actual production fit, then runs the production model, clipping, trend restoration, rescaling, and cadence mapping. This separates a coefficient error from downstream errors. `results[].nativeCoefficientReplay.coefficientSubstitutionRequired` is false when every production coefficient already matches. The application source contains no diagnostic substitution.

The native controls first isolated the original discrepancy:

- Native `DGESV` with the identical captured normal matrix and target reproduces NumPy's coefficients exactly.
- The same framework's exposed `DGETRF` followed by `DGETRS` gives different coefficients.
- Passing the factorization returned by `DGESV` to `DGETRS` reproduces the coefficients exactly. This identified the differing factorization as the next operation to reconstruct.
- Both C- and F-contiguous source matrices are tested for every final fit. First-fit native controls are also recorded. The disagreement is independent of these source-copy layouts, and the LP64 SciPy `DGESV` reproduces the ILP64 NumPy `DGESV`; the ABI alone is not the cause.

The initial scalar variants, 504 blocked-panel/TRSM/GEMM combinations, and 1,512 independently challenged recursive schedules did not reproduce it. Those superseded experiments are indexed in the local [investigation archive](lightkurve-investigation-archive.json). A later native-BLAS hybrid found an exact common structure: outer panels of 64 columns, recursive floor-halves, and scalar reciprocal-scaling leaves. That structure matched all seven SFF defaults, 36 PLD systems, and independent normal matrices.

The remaining BLAS operations were then reconstructed with generic shape rules. The Schur update uses different accumulators for large products, small output tiles, and narrow vector tails. Its portable implementation matched all 2,228 captured full-leading-dimension native updates. The unit-lower panel implementation matched the corresponding 2,228 triangular calls. These primitives made all 479 SFF packed-LU arrays and pivot vectors exact.

The final one-vector solve required another level of blocking. Lower and upper solves use 64-row groups with 32-row local solves, plus distinct updates for the final short output region. Contiguous 64-element dot products have their own fused and separately rounded prefix/tail schedule. After reconstructing those operations, the complete portable coefficient solve matched all 479 systems. The exact normal matrices and targets are its only numerical inputs; native factors and coefficients are diagnostic comparisons.

The implementation is in `apps/web/src/lib/numerics/lapack/`, with reusable BLAS arithmetic in `apps/web/src/lib/numerics/blas/`. Upstream LAPACK sources are pinned in the file headers and the BSD license is included alongside the solver. All runtime calculations execute in TypeScript.

Reproduction
------------

Run from the repository root, using the existing cached matrix and inputs:

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-reference.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-kernels.py
bun scripts/lightkurve-parity/regression-closure-replay.ts
bun test apps/web/tests/regression-closure.test.ts apps/web/tests/sff.test.ts
```

The factor and forward-vector controls can be reproduced separately:

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/lu-all-actual-reference.py
bun scripts/lightkurve-parity/regression-closure-factor-check.ts
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-lower-all-native.py
bun scripts/lightkurve-parity/regression-closure-lower-all-check.ts
```

The native exporter reuses valid schema-3 traces. `nativeUncenteredModel` is evaluated on the actual CSR/dense object before any dense serialization. The replay requires the current schema and verifies native trace hashes against the generated kernel controls. The [harness guide](../scripts/lightkurve-parity/README.md) describes the prestage input prerequisites for a fresh cache.
