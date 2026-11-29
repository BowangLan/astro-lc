# PCA LU and QR arithmetic closure

The PCA source audit found two recoverable differences before SVD. The native `fbpca.pca()` branch structure, seed stream, centering order, power-iteration order, and final QR placement already matched the port. Its LU and QR arithmetic did not match.

The production `permutedLower()` function now uses a right-looking factorization with reciprocal pivot scaling and fused rank-one updates. `lightkurve-pca-factor-closure.json` records exact equality in `sameInputLu[].actual` for all 280 captured native LU inputs and in `independentLu[].actual` for all 24 independent matrices. Those inputs cover both tall and wide randomized PCA branches. The preceding `ml-matrix` result remains under each record's `historical` field.

The new `pcaOrthogonalMatrix()` function follows LAPACK's reflector construction and explicit-Q generation. Its numerical schedule preserves:

- Four FMA lanes for long-vector squared norms, with a separately rounded final scalar, contracted final pairs in lanes two/three, and a contracted pair followed by a third FMA for a three-term tail.
- LAPACK's ratio-based `DLAPY2` magnitude, reciprocal reflector scaling, and `tau` calculation.
- The native matrix-shape selection for the transposed GEMV work vector, including its single-output GEMV path.
- DGER's multiplication of the reflector by `-tau` before its fused update with the work vector. Multiplying the work vector first changes the result.

`packedQr[]` compares the actual production factorization's `packed`, `tau`, and `orthogonal` arrays against native `dgeqrf` / `dorgqr` results. All 19 captured real and independent inputs match every binary64 value. `sameInputQr[].actual` separately compares all 14 captured internal QR operations. `reflectorControls[]` records all 141 actual norm comparisons, and `independentNorms[]` includes 248 additional long-vector norms; every comparison in the native-exact domain matches. All comparisons use `Object.is`, with no tolerance or sign alignment.

The exact QR domain is explicit in `pld-pca-qr.ts`: `rows - columns >= 64`, with nonzero intermediate values between `2^-400` and `2^400`. Other shapes and exponent ranges retain the established `ml-matrix` QR result. The separately labeled small-vector norm controls also match after the verified final-pair and final-third-term contractions; all 752 independent norms now match. The public QR shape support remains unchanged. Every current actual PCA reflector has at least 455 tail entries.

`caseBranches[]` enumerates all 470 native-success PLD configurations using each native stage's input shape and effective `k`. `summary.firstBranches` records 465 randomized tall first stages and five direct-SVD first stages. Across all stages, `summary.allBranches` records 682 randomized tall, 48 randomized wide, and 186 direct-SVD stages. These are branch classifications; the representative same-input kernel controls are identified separately. The full-case first-kernel replay receipt establishes the first subsequent divergent boundary for each configuration.

Reproduce the independent controls after generating the cached native internal traces:

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-pca-factor-native.py
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-pca-qr-native.py
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-pca-qr-steps.py
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-pca-norm-native.py
bun scripts/lightkurve-parity/pca-factor-closure.ts
bunx oxfmt docs/lightkurve-pca-factor-closure.json
bun test apps/web/tests/pca-lu-closure.test.ts apps/web/tests/pca-qr-closure.test.ts
```

The validator calls the production exports `pcaQrFactorization()` and `pcaReflectorNorm()` directly to inspect the actual packed factors and norms. It records `applicationSourceHashes` and `nativeInputHashes`, then rejects source changes during validation. The native steps independently rebuild every captured packed QR result using `dlarfg`, GEMV, and DGER. The generators read cached traces and generate synthetic matrices; they do not search for or download astronomy data. Fourteen strict tests include the previous algorithms as negative controls.
