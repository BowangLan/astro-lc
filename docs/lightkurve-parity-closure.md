# Exact Lightkurve array parity

The [evidence map](lightkurve-evidence.md) identifies the current receipts and
links the maintained reproduction tools.

This continues the [official workflow research](lightkurve-parity.md) and
[initial bug investigation](lightkurve-algorithm-fixes.md). SAP, PLD, and SFF are
in scope; CBV and PRF are excluded. The same three targets and eight cached FITS
products supply all 1,768 saved configurations. No astronomy search or download
was repeated.

Every numerical algorithm mismatch in the declared workflow grid has been
fixed. The [native-input algorithm report](lightkurve-algorithm-results.json)
records `counts.exact=1423` and `counts.mismatch=48`. Those 48 cases are the
frontend SFF cadence-grid contract; their actual retained flux and time arrays
match the unchanged native reference exactly. No native backend constraint is
used to excuse a remaining numerical difference.

## Final measured results

These counts group the algorithm report's `results[].status` by
`results[].method`. Exact means both flux and time arrays, including lengths.

| Method | Exact arrays | Frontend grid mismatch | Both reject | Upstream error | Unsupported |
| ------ | -----------: | ---------------------: | ----------: | -------------: | ----------: |
| SAP    |          346 |                      0 |          18 |              0 |           4 |
| PLD    |          470 |                      0 |          86 |              0 |           4 |
| SFF    |          607 |                     48 |         146 |              7 |          32 |
| Total  |        1,423 |                     48 |         250 |              7 |          40 |

The [actual Create Layer report](lightkurve-worker-after-fixes.json) still has
`counts.exact=334`, `counts.mismatch=1125`, and `counts["app-error"]=12`.
This explains the remaining red in the worker bar: frontend input precision and
output policies were deliberately left unchanged. The
[frontend-input replay](lightkurve-frontend-input-results.json) reproduces every
one of the worker's 1,466 returned flux arrays exactly, including all 1,125
mismatch arrays. Seven of those returned arrays have no successful native
reference because of the upstream empty-`breakindex` bug. The other 12 native
array cases are empty SAP apertures rejected by the worker's finite-flux guard.

The [source-bound ledger](lightkurve-algorithm-triage.json) records
`unresolvedCases=0`. Its `counts` has 334 `verified`, 1,077
`skipped-frontend-input-precision`, 48 `skipped-frontend-shape`, 12
`skipped-frontend`, 250 `both-reject`, seven `skipped-upstream-bug`, and 40
`skipped-unsupported` cases. The 48 grid cases also have a worker input-precision
boundary, so `workerBoundaryCounts["skipped-frontend-input-precision"]=1125`
is an overlapping annotation, not another 1,125 cases. Raw array mismatch
statuses are preserved. The [comparison chart](lightkurve-parity-summary.html)
shows both strict outcomes and the separate dispositions.

## Acceptance and scope

The algorithm target compares native `LightCurve.flux.value` with the production
library result's `flux`, and compares the native time array with the layer input
`FitsObservation.time`. Every numeric value and length must match; corresponding
NaNs and signed zeros compare numerically equal. There is no tolerance, rounding,
post-comparison padding, sign alignment, or subspace-equivalence exception.

The worker target runs the actual Create Layer extraction worker and compares
`LayerWorkerResponse.flux`. Its input passes through frontend FITS decoding and
SAP-to-SFF adapters. The algorithm target calls the same production libraries
with independently exported native storage constructors. Reports record those
constructors under `inputStorage[]`, rather than inferring precision from numeric
values. A difference between those input contracts is recorded separately from
an algorithm defect.

A third diagnostic target, `frontend-inputs`, runs the production libraries with
the frontend's actual input constructors and SAP-to-SFF dtype transition. It
does not change frontend code. The ledger requires its `flux` to match the real
worker array exactly before accepting an input-precision skip. This closes the
boundary with an executed control rather than attributing every difference to
a type annotation.

The executable grid and field mappings are described in
[parameter coverage](lightkurve-parity.md#parameter-coverage-and-limits).
The grid crosses every data source with all three methods, includes unsupported
combinations, crosses the main discrete parameters, and sweeps the remaining
parameters. It does not exhaust continuous values, arbitrary masks, or every
interaction of all swept fields. `--domains FILE` enumerates a declared full
finite Cartesian grid. The inputs are shared sampled observations, up to 512
cadences per product, rather than full-sector corrections. The native runtime
and upstream source identities appear in each report's `referenceEnvironment`.
The requested flux array is the acceptance target; propagated `fluxError`
arrays have not received a global bitwise parity claim.

## Root causes and algorithm changes

The investigation separated each numerical boundary and then verified the final
flux again. Earlier claims that the remaining differences required an unavailable
native backend were too broad. The following operations were reconstructable:

- **Photometry and centroids.** Source-dtype reductions preserve NumPy's float32
  behavior. Threshold masks preserve the reference population and connectivity.
  Quadratic centroid coefficients use the native two-lane FMA reduction and
  separately rounded final product. All 165 real coordinate arrays match; 15
  other real inputs reject on both sides. Independent controls check 60,000
  coefficients. Ten synthetic coordinate differences from native `pow(e, 2)`
  rounding are disclosed in the [centroid controls](lightkurve-centroid-closure.json);
  none affects the real workflow cases.
- **Spline, weighting, and regression assembly.** Spline evaluation preserves
  its contracted de Boor arithmetic. Sparse uncertainty weighting rounds the
  reciprocal in the source uncertainty dtype before multiplying regressors.
  Normal-matrix entries are independently accumulated with FMA rather than
  mirrored or computed with separately rounded products. Sparse targets and
  CSR models preserve their native nonzero order.
- **Storage-specific matrix products.** Dense C- and F-contiguous products have
  different reductions. SFF's full and spline matrices are C-contiguous, while
  its motion component is F-contiguous. Integration passes actual native layout
  explicitly, although logical library data uses `columns[column][row]`.
  [C controls](lightkurve-dense-gemv-closure.json),
  [F controls](lightkurve-column-gemv-closure.json), and
  [PCA product controls](lightkurve-pca-gemm-domain-closure.json) test real and
  independent inputs. Exploratory unsupported shapes remain disclosed.
- **Fused arithmetic.** `fusedMultiplyAdd()` implements correctly rounded
  binary64 multiplication and addition. A bounded fast path retains an exact
  significand fallback near rounding boundaries and extreme values. The
  [original corpus](lightkurve-fma-validation.json) checks 120,589 operations;
  the [additional corpus](lightkurve-fma-fast-validation.json) checks one million.
- **Regression solve.** Both correctors now call the shared portable
  `solveDenseLinearSystem()`. Its blocked/recursive LU, reciprocal pivot scaling,
  Schur updates, packed dot products, and triangular solves reproduce the native
  arithmetic. The [solver receipt](lightkurve-linear-solve-closure.md) verifies
  479 distinct real systems, 1,310 first/final fit bindings, and 120 independent
  systems. The full solve receives only the normal matrix and target vector.
  Native factors or coefficients are never production inputs.
- **Randomized PCA.** The implementation follows the actual fbpca random stream,
  centering, projection, LU, and QR operations. Economic Q's C storage is
  preserved at the next product boundary. SVD reconstruction includes QR/LQ
  preludes, bidiagonal reduction, signed singular-vector accumulation, and
  storage-specific final products. The small bidiagonal leaf is checked against
  actual traces and independent controls in the
  [bidiagonal SVD receipt](lightkurve-pca-bidiagonal-svd-closure.md).

The [complete SVD controls](lightkurve-pca-general-svd-closure.json) verify 292
decompositions in the portable domain, including 17 real inputs. SciPy packs
workspace, input, U, and Vt into one native allocation. Its resulting 8-byte
alignment changes DROT's contraction order. The port derives that layout from
matrix dimensions and workspace size; it never inspects JavaScript addresses or
selects arithmetic using reference values. The guarded smaller dimension is
3–25 and the larger dimension is at most 512, with a finite moderate exponent
domain. The fast-QR route additionally requires `rows - columns >= 64` for its
current long-reflector implementation. Three additional synthetic rank-one controls leave that domain in an
intermediate factor and explicitly exercise the existing fallback. They are not
counted as native-exact decompositions. This finite-domain primitive claim is
separate from the final workflow-array results.

The earlier attempts to fix generic SVD sign conventions or substitute a
mathematically equivalent basis were insufficient. PLD builds higher-order
regressors from PCA columns and applies further seeded projections; a different
basis changes the final flux. Likewise, a generic LU implementation can give
slightly different coefficients on identical matrices. The corrected operations
are generic numerical algorithms, not target-specific outputs or coefficients.

All implementation changes are in reusable libraries with pinned upstream
source links and licenses. No production frontend state, FITS decoder, worker
orchestration, or UI behavior was changed. The build retains third-party notices.

## Frontend cases deferred as requested

The exact field transitions are recorded under
`cases[].frontendBoundaryPaths` in the final per-case ledger:

- Frontend FITS decoding widens `FitsPixelFrames.errors` and scalar
  `FluxSeries.flux` / `FluxSeries.fluxError` from the native source storage.
  `SapResult.flux` and `SapResult.fluxError` also lose source precision at the
  `SffInput.flux` / `SffInput.fluxError` integration boundary. A saved float64
  value cannot safely reveal whether an earlier source was float32. The
  algorithm therefore does not guess the original dtype or force unrelated
  callers into a narrower type. These cases require an input-contract change.
- Twelve empty SAP apertures produce the same all-NaN native and isolated
  arrays. The Create Layer worker rejects a curve with no finite flux. These
  retain `algorithmStatus="exact"` and `workerStatus="app-error"`.
- In 48 quadratic-centroid SFF cases, native Lightkurve removes invalid-centroid
  rows while the layer contract returns the original cadence grid. Their
  retained coefficients, masks, models, and flux values are exact. Raw time and
  flux lengths still differ. These retain `algorithmStatus="mismatch"` and
  record both `algorithmLength` and `nativeLength`.

No frontend state-scheduling or cache race has been established. Input precision,
output-grid policy, and the no-finite-flux guard are explicit deferred boundaries.
A skip is not an exact result and never changes the raw mismatch status.

Seven SFF cases fail upstream on `config.breakindex=[]`, before a native flux
array exists. Other cases are matched rejections or lack required pixels or
centroid columns. They are kept separate from successful array comparisons.

## Reproduction and evidence

```sh
# Offline by default; verifies and reuses the existing products and references.
bun run parity:lightkurve --target algorithm --report docs/lightkurve-algorithm-results.json
bun run parity:lightkurve --target worker --report docs/lightkurve-worker-after-fixes.json
bun run parity:lightkurve --target frontend-inputs --report docs/lightkurve-frontend-input-results.json

# Produce the complete, source-bound per-case classification.
uv run --locked --project apps/api python scripts/lightkurve-parity/triage.py \
  --algorithm docs/lightkurve-algorithm-results.json \
  --worker docs/lightkurve-worker-after-fixes.json \
  --frontend-inputs docs/lightkurve-frontend-input-results.json \
  --baseline docs/lightkurve-parity-results.json \
  --pld-closure docs/lightkurve-pld-closure.json \
  --regression-closure docs/lightkurve-regression-closure.json \
  --pca-kernels docs/lightkurve-pld-first-kernel-closure.json \
  --output docs/lightkurve-algorithm-triage.json

bun scripts/lightkurve-parity/parity-summary.ts
python3 -m unittest discover -s scripts/lightkurve-parity -p test_triage.py
bun test apps/web/tests
bun run check
bun run build
```

`run.ts compare` can rerun a method or case directly without repeating input
preparation or native reference generation. Its `--method` and `--case` options
are useful for local debugging. Complete report commands above omit those
filters. A nonzero comparison exit remains expected when strict frontend
mismatches, rejected configurations, or unsupported combinations exist.

The ledger requires complete unique case-ID coverage, matching `matrixSha256`,
current `applicationSourceHashes`, and identical config/source/reference
identities across targets. It hashes every cached result and reference, and
checks per-case causal evidence. Missing, stale, contradictory, or unsuccessful
proof leaves a numerical case unresolved. A diagnosed but differing algorithm
is still unresolved; the validator has no generic native-backend escape.

The [SFF replay](lightkurve-regression-closure.md) compares each actual iteration's
coefficients before any diagnostic substitution. All 3,247 coefficient arrays
are exact; `nativeCoefficientReplay.coefficientSubstitutionRequired` is false
for every one of the 655 cases. The ledger additionally binds the actual
algorithm artifact's retained flux and time to the hash-verified native trace
and reference, checks every native iteration and first/last alias, and verifies
NaN-only padding. A diagnostic replay cannot hide an incorrect actual array.
The [PLD replay](lightkurve-pld-closure.md) verifies all 470 final arrays, 916 PCA
stage arrays, and 2,334 coefficient arrays exactly. It records independent native
causal controls as well. Diagnostic substitutions live only in ignored cache copies and test
processes. Production algorithms never read a reference result.

Validation passed: 447 frontend/library tests with 219,634 assertions, eleven
independent ledger tests, lint, TypeScript, formatting, and the production build.
The built third-party-notice asset includes Lightkurve, NumPy, fbpca, LAPACK,
SciPy/MINPACK, and Astropy attribution. The ledger tests reject missing frontend
replay, incorrect retained flux/padding, truncated iteration evidence,
contradictory aliases, and unsupported statuses that disagree with the plan.

Large diagnostic matrices remain under `.cache/lightkurve-parity/`. Current
receipts, the original baseline, and strict regression fixtures are committed.
Superseded searches and intermediate reports are indexed in the local
[investigation archive](lightkurve-investigation-archive.json); they are not
prerequisites for current verification. The final workflow reports and
source-bound ledger determine current status.
