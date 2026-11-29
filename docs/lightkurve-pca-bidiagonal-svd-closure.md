# Exact small bidiagonal SVD

The production `pcaSmallBidiagonalSvd(diagonal, offDiagonal, uplo)` in `apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd.ts` matches all 17 saved native PCA bidiagonal leaves exactly. Every value in the returned `diagonal[]`, `left[][]`, and `rightTranspose[][]` matches the corresponding native singular-value, U, and VT arrays. These are kernel controls with identical inputs; they do not by themselves establish full PCA or final light-curve parity.

The source-bound receipt is [`lightkurve-pca-bidiagonal-svd-closure.json`](lightkurve-pca-bidiagonal-svd-closure.json). Its `comparisons[]` records each input ID, family, shape, array hashes, and three difference counts. Actual rows also retain `comparisons[].owners` from the cached native leaf's `cases[].owners`. All `comparisons[].diagonalDifferent`, `comparisons[].leftDifferent`, and `comparisons[].rightTransposeDifferent` values are zero, and `failures` is empty.

The native binding matters. The astronomy oracle uses Accelerate's `$NEWLAPACK` entry points through SciPy. The earlier legacy underscore routines use a contracted DLARTG norm; `$NEWLAPACK` uses separately rounded `f*f + g*g`. DLAS2 uses a mixture: its `abs(g) < max(abs(f), abs(h))` branch contracts the square-plus-accumulator expressions, while its other square-plus-one branches remain uncontracted. The final controls call the actual `$NEWLAPACK` routines. Legacy controls are not substituted for them.

The implementation follows pinned LAPACK DBDSQR, DLASDQ, and the small DBDSDC branch. It keeps the algorithm's convergence tests and sorting order: DBDSQR sorts descending, DLASDQ sorts ascending, and DBDSDC sorts descending again. Preserving those separate passes matters for tied spectra. For lower bidiagonal inputs, DBDSDC applies the saved left rotations after the upper-bidiagonal solve. Its scalar rotations follow the older, safely scaled DLARTG algorithm used by this reference backend.

Read-only inspection and independent native controls also established DROT's product association for contiguous vector pairs, the final scalar, and strided vectors. The optional fourth argument `layout.leftAlignment` records the reference U base offset modulo 16 (0 or 8), and `layout.leftLeadingDimension` records its native column stride. For a rotation beginning at column `a`, the native one-value prefix is `(layout.leftAlignment / 8 + layout.leftLeadingDimension * a) % 2`. That prefix determines whether the remaining vector has a final scalar, whose product association differs. Defaults are 0-byte alignment and leading dimension `n`. `layout.rightAlignment` records the separate VT alignment; both alignments produce identical strided-VT arithmetic in the controls. The implementation reconstructs reference storage without inspecting JavaScript buffer addresses. It embeds no native code bytes, target values, captured arrays, or fitted corrections.

The independent validation covers:

- 4,896 DBDSQR decompositions at orders 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 17, 18, 19, 24, 25, 31, and 32, with upper/lower inputs and normal, positive, graded, split, repeated, zero, rank-deficient, binary-scaled, and mixed-scale spectra. Every U/S/VT value matches. Global binary scales reach `2^-350` and `2^350`; mixed inputs use exponents from −300 to 299.
- 4,320 small DBDSDC decompositions with orders at most 25. Every U/S/VT value matches, including zeros and ties.
- 4,096 DLARTG argument pairs and 4,096 DLAS2 triples with exponents from −600 to 599. Every scalar result matches.
- 8,996 same-value DBDSDC controls across 1,129 base fixtures, all four U/VT alignment combinations, both leading-dimension parities, and the actual 473/512 leading dimensions. Every U/S/VT value matches. Explicit negative-zero fixtures also verify that native DBDSDC returns `U[0][0] = 1` for a one-value `diagonal[0] = -0`.

The public small-leaf contract accepts orders 1–25, an off-diagonal array of length `diagonal.length - 1`, and finite inputs whose nonzero magnitudes are between `2^-400` and `2^400`. Unsupported inputs return `null`, allowing the caller's established SVD fallback. `result.info` retains LAPACK's convergence status. The raw DBDSQR and scalar helpers have separate independent controls; their wider diagnostic corpus does not expand the small-leaf contract.

The durable tests reuse all 17 actual leaf inputs, selected independent cases, and storage-layout controls. They verify exact values, caller input preservation, and the unsupported-input contract. A negative control proves that assuming canonical buffer alignment changes returned U values for these same inputs.

Reproduce using only cached astronomy inputs and native numerical routines:

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-bdsqr-reference.py
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-bdsqr-alignment-reference.py
apps/api/.venv/bin/python scripts/lightkurve-parity/pca-bidiagonal-svd-fixtures.py
bun scripts/lightkurve-parity/pca-bidiagonal-svd-validate.ts
bun test apps/web/tests/pca-bidiagonal-svd.test.ts
```

The independent generator reuses its native artifact when its generator hash and environment metadata match. The actual leaves are generated centrally by `scripts/lightkurve-parity/pca-general-svd-reference.py` from saved PCA traces; no target search or FITS download occurs in this process. The module header links each adapted source to its reference commit and retains LAPACK attribution beside `LAPACK_LICENSE`.
