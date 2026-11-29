# Portable DGESV factorization

The production `factorLu()` helper now reproduces the native DGESV factorization. Its returned `lu` array stores the packed lower and upper factors, `pivots` stores sequential zero-based row swaps, and `info` follows LAPACK's one-based singular-pivot convention. Inputs remain unchanged.

`lightkurve-all-sff-factor-closure.json` records `counts.exactTuples = 479` for `counts.uniqueTuples = 479`. Those exact packed-factor and pivot comparisons cover `counts.exactBindings = 1310` first/final fit bindings across all 655 native-success SFF configurations. Each `results[]` entry preserves its input artifact hash, native artifact, matrix dimension, users, and separate `lu` / `pivots` comparison results. The validator imports the production factorizer.

The independent native corpus contains 168 signed, Gram, and binary-scaled Gram matrices at 28 dimensions from 12 through 317. Every production packed factor and pivot array matches, recorded by `lightkurve-lu-independent-closure.json.cases` and `.exactCases`. Ten strict unit tests include native regression fixtures, the former factorizer as a negative control, singular-pivot reporting, input ownership, and subnormal-pivot division.

The recovered schedule is an outer panel of 64 columns with recursive floor-half panel splits and scalar leaves. A leaf chooses the largest absolute pivot, swaps rows, and scales the lower column by a rounded reciprocal. Subnormal pivots use direct division to avoid an infinite reciprocal. Recursive and outer updates preserve native unit-lower TRSM and Schur-complement arithmetic.

The arithmetic inside those BLAS operations was the missing part of earlier portable LU attempts:

- Large Schur updates start from the existing matrix entry and apply negative FMA updates in increasing inner index. Small kernels use separate accumulated products, paired lanes, output tiles, and vector-output reductions before updating the existing entry. These choices depend on shape.
- Unit-lower TRSM uses a large sequential FMA path and small diagonal blocks. Small blocks process the initial row-count remainder first, then groups of four rows. Their full-prior dot products round before subtraction, followed by the local triangular updates. The two-row and three-row prefixes have distinct operation orders.
- Narrow right-hand sides in a 64-row panel use two 32-row solves with the correctly rounded intervening update. This panel helper has an explicit maximum of 64 rows; it is not a general large standalone TRSM implementation.

A native diagnostic first established the common hybrid structure with actual CBLAS operations and original leading dimensions. The portable reconstruction then matched all 46 representative real/independent packed factors and all 4,456 intermediate TRSM/GEMM outputs before the full 479-tuple gate. Diagnostic native factors are comparison values; production never reads them.

Reproduce the independent factor gate:

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/lu-independent-reference.py
bun scripts/lightkurve-parity/lu-independent-validate.ts
bunx oxfmt docs/lightkurve-lu-independent-closure.json
bun test apps/web/tests/lapack-lu-factorization.test.ts
```

The generator reuses its cached native references while the seed, generator, packages, and BLAS metadata remain unchanged. It performs no astronomy search or download. `sourceHashes` and `nativeManifestSha256` bind the result to its production implementation and reference artifacts.

The files are grouped under `src/lib/numerics/lapack/`, with minimal library-owned types, pinned LAPACK source links, and its upstream license. The shared Schur update lives under `src/lib/numerics/blas/`. PCA's permuted lower factor remains a separate routine because its native SciPy LU call selects a different numerical path. This factor-only gate does not establish final coefficient or light-curve equality; triangular solves and the complete workflow are checked separately.
