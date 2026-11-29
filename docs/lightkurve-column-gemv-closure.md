The column-major matrix–vector multiplication now reproduces the captured NumPy/Apple Accelerate arithmetic exactly for every PLD spline model and every tested independent matrix with at least two output rows. `docs/lightkurve-column-gemv-closure.json.totals` records each validation family; `verifiedCases[]` records each matrix and its exact value count. `failures[]` must remain empty.

The production helper is `apps/web/src/lib/numerics/blas/blas-dense-column-major.ts`. Its logical input is `columns[column][row]`; the callsite selects it when the corresponding native array is F contiguous. `PLDCorrector` uses this layout for its spline design and for `X.T` after Boolean cadence selection. The full concatenated dense PLD design is C contiguous and uses the separate row-major helper. Sparse designs use sorted-column CSR accumulation.

The generic F kernel selects its schedule from `rows` and `coefficients.length`. When `rows >= 8` and their product is at least 1,024, it splits output rows into greedy blocks of 256, 128, 64, 32, 16, 8, 4, 2, and 1. Those blocks use respectively 1, 2, 4, 8, 8, 8, 8, 8, and 8 cyclic FMA accumulators. Opposite accumulator halves are added recursively. Smaller whole matrices use sequential FMA. The accumulation order and contraction both affect the last bits; a sequential sum with ordinary JavaScript products fails many of the same independent fixtures. The one-row native DDOT dispatch is a separate routine outside these workflows; no exact claim is made for that fallback.

The schedule was inferred from independent native random matrices and cancellation probes, then validated on a new seeded corpus with normal, positive, cancellation, and widely scaled values. Boundary cases exercise both sides of the shape threshold and every output block. No target identifiers, reference arrays, fitted corrections, or target-specific branches appear in production.

Regenerate the independent reference only when its generator or native environment changes; the Python runner otherwise reuses its cached reference. Neither command searches for astronomy products or downloads them.

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/column-gemv-closure.py
bun test apps/web/tests/column-gemv-closure.test.ts
```

`nativeMetadata.generatorSha256` identifies the fixture generator. `productionSourceHashes` binds the report to the helper, FMA implementation, and validators; the validator rejects a source mutation during its run. The all-workflow PLD report separately validates the actual design, every normal matrix and right-hand-side vector, fitted coefficients, and final light-curve arrays.
