The SVD composition calls `scipy.linalg.blas.dgemm(alpha=1, beta=0)` with Fortran output storage. Its reduction order differs from the C-output matrix product used by randomized PCA and from the negative-alpha Schur update used by LU. Reusing either product left several SVD output arrays different even when the decomposition inputs and factors were exact.

`apps/web/src/lib/numerics/blas/blas-fortran-matrix-product.ts` exports `multiplyFortranMatrices(leftRows, rightRows)`. `leftRows[row][inner]` and `rightRows[inner][column]` are logical matrix entries. The function returns logical rows as `Float64Array[]`; it reconstructs the positive-alpha native arithmetic directly. Small complete four-row/two-column output tiles use two interleaved FMA accumulators, while scalar tails use sequential FMA. A sufficiently large odd output column uses the native F GEMV output-block reduction. Larger matrix products use sequential FMA; the dispatch uses matrix dimensions and operation count. Independent probes established the 6,400-operation boundary when the smaller output dimension is 4–7, and the 3,072-operation boundary when it is at least 8. This is a numerical reconstruction of the captured native kernel domain, not a claim that every BLAS implementation or arbitrary matrix shape uses the same order.

`docs/lightkurve-positive-fortran-gemm-closure.json` records `counts.exactActualProducts = 16`, `counts.exactIndependentFixtures = 377`, and `counts.exactNativeLayoutControls = 1508`. `actualResults[]` compares every captured general-SVD product, with `actualOperandsSha256` binding the input artifact. `results[].comparisons[]` records all four C/F input-layout combinations against independently generated SciPy outputs. `results[].currentDomain` distinguishes the 192 independent fixtures at current workflow shapes from broader QR/LQ rank, tail, and dispatch-boundary probes. `sourceHashes`, `nativeManifestSha256`, `generatorSha256`, `validatorSha256`, and `results[].nativeArtifactSha256` bind the proof to its source and native arrays. No tolerance, coefficient substitution, data download, or astronomical input modification is used.

`apps/web/tests/fixtures/generate-fortran-gemm-reference.py` independently generates 66 native output-bit fixtures from exactly reproducible binary-fraction inputs. `apps/web/tests/fortran-gemm-closure.test.ts` checks every resulting binary64 output bit through the recorded SHA-256 digest, separately checks a native cancellation fixture whose last row preserves a fused residual, and verifies that a blanket sequential-FMA implementation fails these fixtures. The unit fixtures cover the production shapes and fresh cases immediately around the dispatch boundaries.

Reproduce the native controls and source-bound proof with:

```sh
# Export actual operands from the existing general-SVD native captures.
bun scripts/lightkurve-parity/pca-general-svd-compose.ts
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-positive-fortran-reference.py
bun scripts/lightkurve-parity/regression-closure-positive-fortran-check.ts
bun test apps/web/tests/fortran-gemm-closure.test.ts
```
