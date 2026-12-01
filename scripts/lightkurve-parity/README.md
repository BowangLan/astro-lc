# Lightkurve parity harness

This directory retains the workflow runner, native reference exporters,
source-bound validators, and fixture generators needed by the final numerical
work. Start with the [results and root causes](../../docs/lightkurve-parity-closure.md)
or the [evidence map](../../docs/lightkurve-evidence.md).

The committed native-input report has `counts.exact=1423` and
`counts.mismatch=48`; the latter are verified SFF output-grid differences. The
ledger has `unresolvedCases=0`. The real worker still records strict mismatches
at explicitly deferred frontend boundaries. A disposition never turns a raw
array mismatch into an exact result.

## Everyday verification

Run from the repository root. These checks use committed fixtures and need no
FITS downloads or local astronomy cache:

```sh
bun install --frozen-lockfile
uv sync --locked --project apps/api
bun test apps/web/tests
python3 -m unittest discover -s scripts/lightkurve-parity -p test_triage.py
bun run check
bun run build
```

`test_triage.py` tests rejection of contradictory comparison flags, missing
frontend replay, wrong retained flux/padding, incomplete iterations, and invalid
unsupported-source labels. The numerical tests compare production helpers with
independent native fixtures, including negative controls for former arithmetic.

## Scientific replay

The [workflow research](../../docs/lightkurve-parity.md) documents pinned source
products, imports, sampling, native versions, and parameter domains. Preparation
is offline by default and verifies saved source hashes. Missing products require
an explicit import or `--download`; changing numerical parameters never requires
another astronomy search. Keep the original baseline report unchanged.

```sh
# Reuse shared prepared FITS inputs and unchanged native references.
bun run parity:lightkurve --target algorithm --report docs/lightkurve-algorithm-results.json
bun run parity:lightkurve --target worker --report docs/lightkurve-worker-after-fixes.json
bun run parity:lightkurve --target frontend-inputs --report docs/lightkurve-frontend-input-results.json
```

All three commands execute the production libraries. `algorithm-worker.ts` is a
test-only config adapter: `algorithm` preserves native typed-array constructors;
`frontend-inputs` uses frontend storage and the real SAP-to-SFF dtype transition.
`worker` executes the actual Create Layer worker. A no-finite-flux guard remains
exclusive to the real worker. The acceptance target is corrected flux, with a
separate strict time/length comparison; Monte Carlo uncertainty samples are not
covered by a global bitwise claim.

For a case or method under investigation, bypass preparation and reuse its
oracle directly:

```sh
bun scripts/lightkurve-parity/run.ts compare --target algorithm --method pld --report .cache/lightkurve-parity/pld-debug.json
bun scripts/lightkurve-parity/run.ts compare --target algorithm --case CASE_ID --report .cache/lightkurve-parity/case-debug.json
```

Filtered reports are intentionally rejected by the full ledger. Keep alternate
`--domains`, cadence selections, and debug reports separate from the canonical
workflow plan and report paths. The default grid crosses main parameters and
sweeps others; `--domains` enumerates a declared full finite Cartesian grid.

### Native stage inputs and current causal proofs

On an existing investigation cache, use the recipes in the
[PLD](../../docs/lightkurve-pld-closure.md) and
[SFF](../../docs/lightkurve-regression-closure.md) notes. If those stage inputs
are missing, generate them from the same prepared sources first:

```sh
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
uv run --locked --project apps/api python scripts/lightkurve-parity/pld-prestage-audit.py
uv run --locked --project apps/api python scripts/lightkurve-parity/sff-prestage-audit.py
mkdir -p .cache/lightkurve-parity/pca-closure
cp .cache/lightkurve-parity/pld-prestage-audit/manifest.json .cache/lightkurve-parity/pca-closure/input-manifest.json

uv run --locked --project apps/api python scripts/lightkurve-parity/pca-closure-first-reference.py
bun scripts/lightkurve-parity/pca-closure-run.ts .cache/lightkurve-parity/pca-closure/input-manifest.json
bun scripts/lightkurve-parity/pca-closure-first.ts
uv run --locked --project apps/api python scripts/lightkurve-parity/pca-closure-native.py --output docs/lightkurve-pld-closure.json

uv run --locked --project apps/api python scripts/lightkurve-parity/regression-closure-reference.py
uv run --locked --project apps/api python scripts/lightkurve-parity/regression-closure-kernels.py
bun scripts/lightkurve-parity/regression-closure-replay.ts
```

Use `VECLIB_MAXIMUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` for native controls,
as the main wrapper does. Native caches bind generator, oracle, source, input,
and numerical-environment identities. Current exact claims are for the native
environment recorded in `referenceEnvironment`, not every LAPACK vendor.
Diagnostic substitutions run only in cache clones and native test processes;
production never reads native output arrays.

### Ledger and summary

Wait for all report writers to finish, then format reports before hashing them:

```sh
bunx oxfmt docs/lightkurve-*.json
uv run --locked --project apps/api python scripts/lightkurve-parity/triage.py \
  --algorithm docs/lightkurve-algorithm-results.json \
  --worker docs/lightkurve-worker-after-fixes.json \
  --frontend-inputs docs/lightkurve-frontend-input-results.json \
  --baseline docs/lightkurve-parity-results.json \
  --pld-closure docs/lightkurve-pld-closure.json \
  --regression-closure docs/lightkurve-regression-closure.json \
  --pca-kernels docs/lightkurve-pld-first-kernel-closure.json \
  --output docs/lightkurve-algorithm-triage.json
bunx oxfmt docs/lightkurve-algorithm-triage.json
bun scripts/lightkurve-parity/parity-summary.ts
```

Comparison commands exit nonzero for strict mismatches and rejected
configurations. That is expected with verified frontend skips. The ledger exits
nonzero for unresolved cases or rejects stale/inconsistent evidence; a zero
ledger exit is not an assertion that every worker array matches. Do not change
sources during a run or format pinned reports after producing the ledger.

## Tool families

| Tools                                                                                                       | Role                                                                                      |
| ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `check.py`, `prepare.py`, `products.json`, `reference.py`, `library-inputs.py`                              | Pinned data preparation, offline orchestration, oracle, and native constructors           |
| `run.ts`, `parity-matrix.ts`, `algorithm-worker.ts`, `exact-comparison.ts`, `parity-application-sources.ts` | Saved configurations, real library/worker execution, strict comparison, and source guards |
| `triage.py`, `test_triage.py`, `parity-summary.ts`                                                          | Validated dispositions, negative tests, and derived summary                               |
| `pld-prestage-audit.*`, `pca-closure-{first-reference.py,run.ts,first.ts,native.py}`                        | PLD stage inputs, all-stage outputs, and full causal proof                                |
| `sff-prestage-audit.*`, `regression-closure-{reference.py,kernels.py,replay.ts}`                            | SFF native traces, every iteration, models, and retained flux                             |
| `*-validate.ts`, `*-closure.ts`, their native exporters and fixture generators                              | Independent numerical receipts; follow the linked family notes in the evidence map        |

Some native exporters and validators retain older filenames because receipts
pin their paths and source hashes. A retained helper that looks exploratory may
still export operands, implement an independent control, or be a hashed
dependency of a current receipt. It is not used by production.

Optional primitive investigations can need additional operand captures beyond
the main workflow cache. In particular, the seven `regression-closure-models/`
captures consumed by the dense GEMV validator and the
`pca-closure-internal/full-svd-case-ids.json` selection used by two-column probes
originated in the investigation cache. Preserve those files when refreshing an
existing cache; their initial capture/selection does not yet have a standalone
bootstrap command. This does not affect the committed fixture tests or the
main workflow/PLD/SFF reproduction path. Read-only native disassembly is also an
optional platform-specific provenance step, not an application dependency.

## Cache boundaries

| Local path under `.cache/lightkurve-parity/`                                                    | Contents                                                                                  |
| ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `raw/`, prepared source products, `datasets.json`                                               | Once-imported/downloaded bytes and the shared selected inputs                             |
| `workflows/plan.json`, `workflows/reference-index.json`, `references/`                          | Saved matrix and unchanged native arrays                                                  |
| `workflows/actual-algorithm/`, `workflows/actual/`, `workflows/actual-frontend-inputs/`         | Actual returned arrays hashed by the three result reports                                 |
| `library-inputs/`, `pld-prestage-audit/`, `sff-prestage-audit/`                                 | Native storage constructors and stage inputs                                              |
| `pca-closure/`, `pca-first-stage/`, `regression-closure-native/`, numerical-control directories | Native traces and independent kernel inputs                                               |
| `history/`                                                                                      | Superseded schedule searches and intermediate reports; excluded from current verification |

Result JSONs contain comparison metrics and array-artifact hashes, rather than
the complete returned arrays. Preserve the `workflows/actual*` and `references/`
directories when cleaning an existing cache: the final ledger validates them.
The committed [archive index](../../docs/lightkurve-investigation-archive.json)
records original paths, hashes, and replacements for locally archived
experiments. A clean checkout does not need that historical payload.
Historical scripts assume their original relative paths; restore them to the
manifest's `originalPath` before attempting a historical rerun.

## Pi Mensae transit pipeline

The separate `pi-mensae` suite covers the full tutorial light-curve workflow in
addition to the historical correction matrices. It does not change the existing
PLD/SFF/CBV plan or its ledger/counts.

```sh
# Typecheck the real worker replay, test parity infrastructure, and run the suite:
bun run parity:lightkurve:test
# Run only the fresh native-versus-worker comparison:
bun run parity:lightkurve --suite pi-mensae
# Optional zero-tolerance audit (expected to expose documented float roundoff):
bun run parity:lightkurve --suite pi-mensae --strict-exact \
  --report .cache/lightkurve-parity/pi-mensae/strict-report.json
```

No download or investigation cache is needed. The suite verifies the SHA256 of
the checked-in full Sector 1 SPOC PDC FITS fixture, then generates a fresh native
Lightkurve oracle. It compares against the actual Studio FITS worker, analysis
worker (including captured intermediates), and fold/bin worker. The committed
browser-reference flux arrays are not used as the oracle.

`pi-mensae-parity.py` and `pi-mensae-replay.ts` share the benchmark case’s named
field contract/policy, not native output values. Compared fields cover flattened,
time-masked, clipped and folded `time`, `flux`, `fluxError`, and `sourceIndices`,
plus original folded observation times and final bin means/errors/grid/counts
and many-to-one cadence lineage. The full tutorial yields 16,169 retained
cadences and 1,806 bins from 18,264 quality-selected input cadences.

Folding phases, period, epoch, cadence identities, bin counts and membership are
exact. Explicit flux/uncertainty tolerances cover source float32/SciPy flattening
roundoff, with a 1e-12-day allowance only for Astropy bin midpoints. A tolerated
comparison is reported `within-tolerance`, never `exact`. Negative tests reject
even a one-ULP change to period, epoch, counts, or cadence membership, as well as
missing required stage/lineage fields. Strict-exact mode overrides tolerances.

Outputs default to `.cache/lightkurve-parity/pi-mensae/`:

- `native.json`: newly computed native arrays and package/runtime versions.
- `studio-worker.json`: actual worker arrays, applied settings, provenance, and
  source fingerprints.
- `report.json`: `validation.status`, per-field differences/tolerated metrics,
  comparison policy, source identity, timestamps, and SHA256-bound array artifacts.

`--report` selects another ignored/external report path; generated output cannot
overwrite tracked data. Worker errors, missing fields, identity mismatches, and
out-of-bound differences exit nonzero. Target/domain/import/cadence overrides
are rejected: this suite intentionally runs the full checked-in source through
actual Studio workers.

The matching runtime cases are registered in the [benchmark catalog](../astro-benchmark/README.md#pi-mensae-tutorial-workload).
The [browser checks](../../docs/browser-debugging.md) separately verify that the
worker result reaches the real chart with its expected symbols and uncertainty
geometry, and that changing the epoch causes reference comparison to fail.
