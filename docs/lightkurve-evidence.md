# Lightkurve evidence and maintenance

Start with [the final results and root causes](lightkurve-parity-closure.md).
[Workflow research](lightkurve-parity.md) defines the three targets, eight data
sources, parameter grid, input sampling, and official Lightkurve API mappings.
The grid is finite; it does not establish parity for every continuous parameter
value, every possible input, or propagated uncertainty samples.

## Current workflow evidence

| Artifact                                                         | Fields to inspect                                                                                      | Purpose                                                                    |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| [Native-input algorithms](lightkurve-algorithm-results.json)     | `counts`, `results[].flux`, `results[].time`                                                           | Strict returned-array comparisons with native input storage                |
| [Actual Create Layer worker](lightkurve-worker-after-fixes.json) | `counts`, `results[].status`, `inputStorage[]`                                                         | The production worker with frontend input contracts                        |
| [Frontend-input control](lightkurve-frontend-input-results.json) | `results[].actualArtifactSha256`, `inputStorage[]`                                                     | The same libraries with frontend storage and SAP-to-SFF transitions        |
| [Per-case ledger](lightkurve-algorithm-triage.json)              | `unresolvedCases`, `cases[].disposition`, `cases[].frontendBoundaryPaths`                              | Validated reasons for each outcome; raw mismatch statuses remain unchanged |
| [PLD causal controls](lightkurve-pld-closure.json)               | `results[].controls.actualFinal`, `results[].pcaStagesExact`, `results[].regressionSystems`            | Full PCA, regression, and final-flux boundaries                            |
| [PLD kernel controls](lightkurve-pld-first-kernel-closure.json)  | `results[].operations`, `results[].stages[].kernelTraceAvailable`                                      | Internal kernel checks and explicitly identified output-only stage checks  |
| [SFF causal controls](lightkurve-regression-closure.json)        | `results[].iterationCoefficients`, `results[].nativeCoefficientReplay.coefficientSubstitutionRequired` | Every production fit plus retained samples and output-grid policy          |
| [Original worker baseline](lightkurve-parity-results.json)       | `counts`, `results[].status`                                                                           | Historical comparison input, deliberately not refreshed                    |

The ledger pins report bytes in `algorithmReport`, `workerReport`,
`frontendInputReport`, `baselineReport`, and `evidenceReports`. Its
`applicationSourceHashes` and `harnessSourceHashes` must match the current
files. Numerical dependencies also have package and entrypoint hashes.
Formatting or editing a pinned report requires regenerating the ledger and
then the [summary chart](lightkurve-parity-summary.html).

The detailed JSON receipts and durable test fixtures are committed deliberately.
They make individual cases and disclosed exceptions reviewable without access
to the investigation machine. Git attributes mark these generated data files so
code review can focus on their numerical implementations and producers; the
complete evidence remains available. FITS downloads, selected input arrays, native
trace matrices, raw worker outputs, and experimental logs remain in the ignored
`.cache/lightkurve-parity/` directory. No production algorithm reads that cache.

## Numerical evidence

| Family                         | Explanation and reproduction                                                                                                                                                                                                                       |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Centroids and fused arithmetic | [Root causes](lightkurve-parity-closure.md#root-causes-and-algorithm-changes), [centroid receipt](lightkurve-centroid-closure.json), [FMA receipt](lightkurve-fma-validation.json), [fast-path receipt](lightkurve-fma-fast-validation.json)       |
| C/F matrix-vector products     | [Row-major](lightkurve-dense-gemv-closure.md), [column-major](lightkurve-column-gemv-closure.md)                                                                                                                                                   |
| PCA matrix products            | [Projection products](lightkurve-pca-gemm-closure.md), [Fortran-output products](lightkurve-positive-fortran-gemm-closure.md)                                                                                                                      |
| Regression solve               | [Full solve](lightkurve-linear-solve-closure.md), [LU factors](lightkurve-lu-factorization-closure.md), [packed dot products](lightkurve-packed-dot-closure.md)                                                                                    |
| PCA factorizations             | [LU/QR](lightkurve-pca-factor-closure.md), [LQ](lightkurve-pca-lq-closure.md)                                                                                                                                                                      |
| SVD                            | [Two columns](lightkurve-pld-two-column-svd.md), [bidiagonal reduction](lightkurve-pca-bidiagonal-factor-closure.md), [bidiagonal solver](lightkurve-pca-bidiagonal-svd-closure.md), [complete composition](lightkurve-pca-general-svd-closure.md) |

Exact claims have explicit shape, storage, exponent, and native-runtime bounds.
Synthetic power-rounding differences, guarded fallbacks, and exploratory shapes
outside the workflow domain remain recorded as non-exact. They are not used to
inflate workflow passes or to assert that further algorithm work is impossible.

## Reproduction order

The [harness guide](../scripts/lightkurve-parity/README.md) describes the retained
tools and cache prerequisites. On a clean checkout, install the locked Bun and
Python dependencies first. Durable library tests do not require the astronomy
cache:

```sh
bun test apps/web/tests
python3 -m unittest discover -s scripts/lightkurve-parity -p test_triage.py
bun run check
bun run build
```

For a full scientific replay, use the shared cached products or explicitly
import/download missing pinned products as described in the workflow research.
Keep the historical baseline unchanged. Run workflow comparisons and current
PLD/SFF proof producers before the ledger. Format the generated reports before
the ledger hashes their bytes; format only the ledger afterward. Generate the
summary last. A numerical source change invalidates the old proof maps and
requires fresh comparisons; changing a report label is not a numerical fix.

Superseded schedule searches and intermediate reports are kept only in a local
ignored investigation archive. The committed archive manifest identifies their
original paths and hashes. They are not prerequisites for the retained tests,
final ledger, or documented current reproduction path.
