The randomized-PCA matrix products now use a portable fused multiply-add kernel in `apps/web/src/lib/numerics/blas/blas-dense-matrix-product.ts`. Each output contracts products in increasing inner-dimension order. This fixes the first arithmetic divergence before PCA's LU normalization; a blanket SVD explanation would have missed it.

The native-exact claim is bounded to the captured workflow domain. [The independent domain report](lightkurve-pca-gemm-domain-closure.json) records 156 exact fixtures: all 39 genuine matrix-product shapes derived from every current workflow's randomized PCA calls, each tested with C/C, C/F, F/C, and F/F operand layouts. These come from 18 distinct randomized input shapes, with native ranks 3 or 16 and projection block widths 5 or 18. All 220 captured native internal matrix products, including later power iterations and the wide 512-by-816 input, also match exactly with unchanged native operands. Seven initial centered projections across four sources match exactly before the first LU call.

Vector products use separate native-layout arithmetic: the tall branch's `center.dot(random)` uses the column-major GEMV helper, and the wide branch's `random.dot(ones)` uses the row-major helper. The production PCA wrapper selects these contracts explicitly. Replacing all products with one accumulation rule would change those vectors.

The helper remains mathematically valid outside the proven domain, but exact native parity is not promised there. Extra rank-1/rank-8 checks produced 274 exact fixtures out of 280. The six residual fixtures belong to rank 1: the tiny 3-by-4 output with inner dimension 512, and the 473-by-3 output with inner dimension 3 and a column-major right operand. The latter differs at only the final output row. Broader arbitrary tiny-matrix probes, indexed in the local [investigation archive](lightkurve-investigation-archive.json), exposed different native reduction kernels: 1,147 of 1,260 independent fixtures matched. These are explicitly outside the current workflow domain; they are not classified as fixed or impossible to fix, and no data-specific exceptions were added to production. The six out-of-domain residuals remain in the committed domain report.

`kernelSourceHashes`, `nativeManifestSha256`, `nativeInternalTraceHashes`, and the validator hashes in the report bind these arithmetic checks to their actual inputs and implementations. The full application replay in [lightkurve-pld-first-kernel-closure.json](lightkurve-pld-first-kernel-closure.json) separately verifies the first native operation for all 470 PLD cases after integration. This matrix-product evidence makes no claim that the remaining QR or SVD decompositions match.

Reproduce using the existing cached sources and native captures:

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-pca-gemm-native.py
bun scripts/lightkurve-parity/regression-closure-pca-gemm.ts
bun scripts/lightkurve-parity/regression-closure-pca-gemm-internal.ts
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-pca-gemm-domain.py
bun scripts/lightkurve-parity/regression-closure-pca-gemm-validate.ts .cache/lightkurve-parity/regression-closure-pca-gemm-domain docs/lightkurve-pca-gemm-domain-closure.json
bun test apps/web/tests/pca-gemm.test.ts
```
