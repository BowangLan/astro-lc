# Exact small bidiagonal reduction

`pcaBidiagonalFactor(input)` and `pcaBidiagonalOrthogonal(packed, tauq, taup)` in `apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-factorization.ts` match all 17 saved native PCA reduction inputs exactly. The compared output fields are `result.packed[][]`, `result.diagonal[]`, `result.offdiagonal[]`, `result.tauq[]`, `result.taup[]`, `vectors.leftOrthogonal[][]`, and `vectors.rightOrthogonalTranspose[][]`.

The source-bound receipt is [`lightkurve-pca-bidiagonal-factor-closure.json`](lightkurve-pca-bidiagonal-factor-closure.json). Its `cases[].differenceCounts` records zero differences in all seven fields for the 17 actual inputs and 1,386 independent matrices. `failures` is empty. These are same-input kernel controls; final PCA and light-curve parity require separate integration receipts.

The implementation preserves the unblocked LAPACK DGEBD2, DORG2R, DORGL2, and DORGBR schedules. It reduces matrices with at least as many rows as columns to upper bidiagonal form, and wide matrices to lower bidiagonal form. `result.offdiagonal[]` stores the corresponding superdiagonal or subdiagonal. Native `$NEWLAPACK` DLARFG/DLARF calls reconstructed the whole native DGEBRD output for all 17 actual inputs while retaining each matrix's original Fortran leading dimension. The portable implementation separately matches all 371 captured reflector-generation controls and all 354 reflector-application controls.

The numerical associations are explicit: contiguous reflector tails use the shared four-lane norm; strided tails use two FMA lanes. Left reflector applications use transposed GEMV and scale `-tau * vector[row]` before the rank-one FMA update. Right applications use column-major GEMV and scale `-tau * work[row]`. Last-nonzero-vector and last-nonzero-matrix trimming preserve the native GEMV shapes. The single-output transposed GEMV retains its 256-term blocks and contracted interior with separately rounded final products.

The independent corpus spans 99 rectangular/square shapes, with minimum dimension at most 25 and maximum dimension from 1 to 512. It includes normal, positive, zero, rank-deficient, triangular, binary-scaled, and mixed-scale groups, with two trials per shape and group. Every packed reduction, diagonal, off-diagonal, reflector coefficient, and reconstructed orthogonal-vector value matches native DGEBRD/DORGBR. Separate signed-zero controls prove native DLARFG treats `alpha = -0` as nonnegative when its tail norm is nonzero; all 42 controls match with `Object.is`.

The public reduction returns `null` outside its measured shape and exponent domain: nonempty rectangular inputs with both dimensions at most 512, minimum dimension at most 25, and finite input/reflector values whose nonzero magnitudes lie between `2^-400` and `2^400`. Raw reflector helpers support the SVD prelude under the caller's corresponding domain checks. Inputs are copied, and library modules have no frontend dependencies. Pinned upstream links and LAPACK attribution are retained in the module header beside `LAPACK_LICENSE`.

The 28 strict tests reuse all 17 actual inputs, eight independent cases, and all signed-zero controls. They also verify caller input preservation and unsupported-input fallback.

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-bidiagonal-reference.py
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-bidiagonal-independent.py
apps/api/.venv/bin/python scripts/lightkurve-parity/pca-bidiagonal-factor-fixtures.py
bun scripts/lightkurve-parity/pca-bidiagonal-factor-validate.ts
bun test apps/web/tests/pca-bidiagonal-factorization.test.ts
```

Generators reuse their cached numerical artifacts when their source and environment metadata match. Astronomy inputs are read from the existing PCA trace cache; no search or FITS download occurs.
