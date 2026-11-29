# Portable regression solve

The production `solveDenseLinearSystem(matrix, target)` in
`apps/web/src/lib/numerics/lapack/lapack-linear-solve.ts` receives the normal
matrix and right-hand-side vector assembled by PLD or SFF. It computes its own
pivoted LU factors and triangular solves. Production does not call Python,
Accelerate, or a reference-output cache.

The [source-bound receipt](lightkurve-linear-solve-closure.json) checks all 479
unique cached SFF systems, bound to 1,310 first/final fits across 655
configurations. `counts.fullExact`, `counts.exactFitBindings`, and
`counts.independentExact` report exact coefficient comparisons. The independent
corpus contains 120 signed or diagonally dominant matrices across 60 dimensions;
each input's binary64 bytes must match `independent[].inputSha256` before its
coefficients are compared. These are primitive solver checks. Final corrected
light-curve comparisons are recorded separately in the workflow reports.

The root cause was the native execution schedule. Ordinary scalar LU, an
exposed legacy factorization, and generic `ml-matrix` solves produced different
low bits on identical input. The matching implementation uses 64-column outer
panels, recursive floor-halved panels, reciprocal pivot scaling, native-order
Schur updates, and storage-specific triangular reductions. The lower/upper
solves also reproduce 64/32-element blocks, residual row updates, and the packed
dot product's separately rounded products. The implementation retains the exact
software FMA fallback for difficult binary64 rounding cases.

The earlier characterization of this category as an unavailable native backend
was too broad. Reconstructing these operations removed that algorithm
difference. The [LU controls](lightkurve-all-sff-factor-closure.json),
[packed-dot controls](lightkurve-packed-dot-closure.json), and independent tests
check intermediate factors and products as well as final coefficients.

```sh
bun scripts/lightkurve-parity/regression-closure-upper-all.ts --complete
bun test apps/web/tests/lapack-solve-closure.test.ts
```

The full-solve branch reads only `normal` and `target` from each cached native
tuple. A separate `results[].upper` diagnostic deliberately reads native LU and
forward vectors to isolate the upper solve; it is not the full-solve proof.
`sourceHashes` binds every production numerical dependency, and start/end
checks reject edits during verification. The receipt pins native artifact,
manifest, independent-fixture, and validator hashes. No new astronomy search or
download is needed.

Exactness is established for the recorded native environment and tested
dimensions, layouts, and inputs. It is not an assertion that every LAPACK vendor
uses the same bitwise schedule. Singular systems and incompatible dimensions
raise errors; tests also verify that inputs and supplied factors are unchanged.
