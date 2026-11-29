The two-column PCA SVD now reproduces the captured native DGESDD path with a generic QR → triangular SVD → matrix product implementation. Production uses `apps/web/src/lib/correctors/pldcorrector/pld-pca-svd.ts`; no target identifiers or reference arrays appear in that module. Other shapes, unsupported input ranges, and rank-deficient triangular factors retain the existing SVD fallback.

`docs/lightkurve-pld-two-column-svd-closure.json.productionCases[]` records strict U/S/V comparisons for 282 decompositions. These include all 12 actual two-column PCA inputs in the workflow matrix, 15 independent row counts from 66 through 513, all four output-row remainders, and normal, positive, nearly dependent, widely scaled, orthonormal, and centered orthonormal inputs. Every recorded `uExact`, `sExact`, and `vExact` is true. `productionLeaf[]` contains 1,024 exact comparisons against native DLASV2; `productionNorms[]` contains 752 exact independent DNRM2 comparisons, including the small-vector counterexamples that distinguished the final tail contractions.

Three details affect the resulting bits. DLASV2 contracts the relative-difference square, the final rotation square, and the left-rotation multiply-add. Native column-major rank-two DGEMM adds separately rounded products in four-row blocks and uses a contracted update for its final one to three rows. DBDSQR first splits a sufficiently small bidiagonal coupling, then preserves the upstream singular-vector sign and ordering rules. Its convergence threshold is part of the SVD algorithm; all test comparisons remain exact, with no tolerance or rounding.

`pcaQrFactorization()` supplies the packed QR factors and explicit Q. Its DNRM2 reduction uses FMA for both two-term tails and the third term of a three-term tail. The former uncontracted forms passed many ordinary inputs but failed the new independent counterexamples. The direct regression cases are retained in `apps/web/tests/fixtures/pca-reflector-norm-reference.json` and `pca-reflector-norm.test.ts`.

The helper removes the first PCA discrepancy for four workflow cases. Three of those cases have no later PCA stage. The K2 case also performs pixel PCA, so its internal replay continues to the next stage rather than declaring the entire PCA pipeline exact after matching only the background.

Reproduce the native fixture, production proof, and strict tests using the existing cache:

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/pca-closure-two-column.py
bun scripts/lightkurve-parity/pca-closure-two-column.ts
bun test apps/web/tests/pca-two-column-svd.test.ts apps/web/tests/pca-reflector-norm.test.ts
```

The native generator reuses `.cache/lightkurve-parity/pca-first-stage/`, the full representative traces in `pca-closure-internal/`, and the independent norm corpus. It performs no astronomy searches or downloads. The proof records `metadata.applicationSourceHashes`, `metadata.generatorSha256`, `metadata.nativeGeneratorSha256`, and hashes of both native input corpora. LAPACK source links are pinned in the production headers, with its license retained beside the implementation.
