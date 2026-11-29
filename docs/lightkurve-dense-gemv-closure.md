# Exact C model matrix multiplication

The production helper `multiplyDenseRowMajor()` reproduces every captured native C-contiguous corrector model product. In `lightkurve-dense-gemv-closure.json`, `totals["actual-pld-C-full-model"]` records 466 exact arrays / 233,873 exact values; `totals["actual-sff-C-full-model"]` records seven exact arrays / 3,502 exact values. The helper receives the captured `columns`, `coefficients`, and output row count, and its returned number array is compared with the native capture's `expected` array using `Object.is` for every value.

The same report records 1,007 independent synthetic arrays / 173,246 values. These include four distributions (normal, positive, cancellation, and binary-scaled), matrix sizes around native dispatch boundaries, rows 2–1,024, and widths 1–1,025. Across actual and synthetic captures, all 1,480 arrays / 410,621 values match. `verifiedCases[]` records each capture's `id`, `family`, `shape`, `exactValues`, and `expectedValues`; `failures` is empty. The former sequential product-and-sum calculation differs on 219,108 values, recorded under each family's `historicalSequentialDifferentValues` field.

The root cause was the reduction schedule and contraction, both selected by matrix shape and memory layout. The C native kernel uses:

- For at least eight rows and at least 1,024 matrix elements: 32 cyclic FMA accumulators, cross-halving from 32 to 16 to eight to four lanes, followed by the left-associated sum of those four lanes.
- For smaller shapes: independent blocks of 256 columns. Blocks of length less than four use sequential products. Other blocks use two FMA accumulators through the final one or two terms; their remaining products round separately before entering the appropriate lane. Block results add sequentially.

Changing the final four-lane sum to an adjacent-pair tree, replacing FMA with a product followed by addition, or contracting the scalar tails changes binary64 outputs. The implementation derives those operations from independent native input experiments; it embeds no target values, fitted offsets, or dataset branches. The shared `fusedMultiplyAdd()` helper supplies correctly rounded contraction.

`nativeMetadata.numpy`, `nativeMetadata.numpyGitRevision`, and `nativeMetadata.blas` identify the reference environment. The NumPy source revision is `afcbc6d21a88a7b59c5bfe115198e24ed51b3dae`, and its BLAS configuration names Accelerate. File headers pin the upstream NumPy BLAS dispatch and Lightkurve model multiplication sources. Apple's internal arithmetic implementation is reconstructed from measured native outputs. `productionSourceHashes` pins both production arithmetic files and both evidence scripts, and the validator rejects source changes during a run.

Run from the repository root:

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/dense-gemv-closure.py
bunx oxfmt docs/lightkurve-dense-gemv-closure.json
bun test apps/web/tests/dense-gemv-closure.test.ts
```

The driver reuses `.cache/lightkurve-parity/dense-gemv-closure/native.json` while its generator and environment metadata remain unchanged. It also reuses the already captured PLD references listed in `.cache/lightkurve-parity/pca-closure/dot-manifest.json`, the existing C random fixtures, and the SFF references in `.cache/lightkurve-parity/regression-closure-models/`. Generate those application captures using the main parity workflow before running this stage validator. No astronomy search or download is performed. Five strict tests use 172 compact native fixtures; each fixture preserves `shape` for native dispatch and the independent input row under `values`.

The measured exact native domain has at least two output rows. A one-row matrix selects native DDOT's separate reduction; the production helper documents a mathematically correct scalar fallback for that shape and makes no native bit-match claim for it. No captured PLD or SFF C model uses that fallback. These tests isolate the model product given identical coefficients; final light-curve parity also depends on the fitting, clipping, and output transformations tested by the full workflow runner.
