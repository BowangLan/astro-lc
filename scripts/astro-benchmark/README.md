# Core astronomy benchmarks

Performance benchmarks for the production TypeScript algorithms and the installed
native Lightkurve package, with an untimed scientific-output check for every selected
case/version (zero-tolerance exact by default, with explicit per-case tolerances for
solver/FFT/spline-backed cases). Validation runs outside timing and uses the same
small workload catalog; it does not enumerate parameters. No browser, application
server, or worker transport is required for the default providers. The optional
[browser providers and measured results](browser-results.md) run real Chromium
dedicated workers, including the production Rust WASM bin adapter.

## Run

For browser WASM binning, install Chromium once with
`bunx playwright install chromium`, then run:

```sh
bun run benchmark:astro:browser:test
bun run benchmark:astro:browser --samples 15 --warmup 30 --min-sample-ms 100
```

This command builds WASM and portable native Rust, then compares Bun TypeScript,
Lightkurve, native Rust, Chromium TypeScript, and Chromium WASM on the full Pi
Mensae binning workload. The separate `browser-providers.json` registry can also
be passed to `benchmark:astro run`; unsupported browser operations return
`status="unsupported"` without a fallback. Both browser providers currently
support only `lightcurve.bin`, the sole exported production WASM operation.
See [timing boundaries, receipts, and interpretation](browser-results.md).

From the repository root, with Bun, Python/uv, and the normal project dependencies
installed:

```sh
# First preparation may download missing official science/calibration FITS files.
bun run benchmark:astro:prepare --download

# Later preparation is offline; run reuses the existing prepared manifest directly.
bun run benchmark:astro:prepare
bun run benchmark:astro list
bun run benchmark:astro run

# Smaller selection, strict 0-ULP audit, or longer measurement runs.
bun run benchmark:astro run --case '*pld*' --samples 10 --warmup 3
bun run benchmark:astro run --strict-exact
bun run benchmark:astro run --provider typescript --case '*flatten*'
bun run benchmark:astro run --samples 10 --threads 1 --timeout 300

# Infrastructure, comparison-contract, and protocol tests.
bun run benchmark:astro:test
```

The `benchmark` optional Python dependency group supplies the legacy PRF package's
`oktopus` and `autograd` dependencies. `uv run --locked --extra benchmark` installs
the locked optional environment. It does not add these dependencies to normal
application installations.

The CLI also runs with standard Python, allowing future Rust/native providers to
use prepared data without importing or installing Lightkurve:

```sh
python3 scripts/astro-benchmark/benchmark.py run --provider typescript
python3 scripts/astro-benchmark/benchmark.py list --providers
```

Preparation still requires the scientific Python environment. Missing input data
never triggers an astronomy search or download during a timed call. `run` prepares
missing default manifests offline; add `--download` explicitly to permit missing
downloads. `--case` accepts an exact ID or quoted shell-style glob and can repeat;
`--provider` can repeat. An unknown selection fails rather than running everything.

## Local data and workloads

All raw FITS files, calibration files, selected FITS files, numerical dataset JSON,
receipts, manifests, and timing results live in `.cache/astro-benchmark/`, which
Git ignores. `--cache` can select another ignored cache or a location outside the
repository. Generated reports are also rejected if their output path would be
tracked or would overwrite a manifest, registry, or prepared dataset.

The preparation script reuses verified raw products from
`.cache/lightkurve-parity/raw/` read-only when available. A clean checkout downloads
the same source observations directly from MAST and PRF/CBV calibration directly
from STScI. Source URLs, SHA-256 hashes, FITS row selections, scalar precision, time
metadata, and quality policy are recorded locally. Existing cached data is verified
before reuse; native SAP/PLD also verify the referenced selected FITS checksum
before opening it. Changing benchmark parameters does not require new downloads.

The suite uses six prepared datasets shared across fifteen cases:

| Dataset                                                  | Samples | Used for                                         |
| -------------------------------------------------------- | ------: | ------------------------------------------------ |
| Kepler Q0 target-pixel file                              |     473 | SAP sum, default PLD                             |
| K2 Campaign 6 target-pixel file                          |     512 | SAP mean, first-order PLD/PCA, SFF               |
| Pi Mensae Sector 1 SPOC PDC light curve                  |  18,264 | Full tutorial pipeline, standalone phase binning |
| TESS Sector 2 SAP light curve                            |   4,096 | Flatten, fold, outliers, BLS, Lomb–Scargle       |
| Kepler Q0 SAP light curve with eight real CBVs           |     469 | Gaussian-prior CBV correction                    |
| Kepler target pixels with five real PRF calibration HDUs |       8 | Single-star PRF fitting                          |

The Pi Mensae dataset retains the full eligible Sector 1 curve; the other counts describe selected observations, not full-sector/full-campaign runs.
Selection retains original measurements in ascending time order, preserves source
pixel dtypes, and keeps quality flags. Known invalid input rows are removed during
preparation. `manifest.datasets[].provenance.selection` records the exact selected
FITS rows and `manifest.datasets[].provenance.qualityPolicy` records the policy.

Pi Mensae uses the checked-in official FITS fixture, verified against the source
SHA256 in `apps/web/tests/fixtures/pi-mensae-sector1-reference.json`. Preparation
records raw FITS row selection and observation-cadence `sourceIndices`, applies
quality bitmask 17087, selects `PDCSAP_FLUX`, and performs no cadence subsampling.
Its native reference is freshly executed; committed expected flux is not consumed
by either benchmark provider.

Common settings are deliberately limited: SAP sum/mean with pipeline masks; default
PLD and first-order PLD with four PCA components; SFF with twenty windows/five bins;
CBV Gaussian-prior correction with eight vectors; flatten windows 101 and 301;
three-day folding; iterative five-sigma outlier rejection; and BLS/Lomb–Scargle
searches on a shared 1,024-trial period grid with preprocessing disabled.
PRF uses eight frames and explicitly bounded Powell fitting. The case catalog,
derived-option builders, and per-case validation policies live in
`benchmark_cases.py`; `prepare_data.py` resolves them into the generated
`manifest.cases[].options`, `.notes`, and `.validation` fields without invalidating
cached dataset receipts when only cases change.

## Timing boundary

Each provider/case runs in its own process, sequentially. The provider loads data
and prepares reusable inputs before timing the scientific callable. Defaults are
one warmup, five measured samples, a target of 25 milliseconds per sample, and at
most 1,000 invocations per sample. Slow operations use one invocation per sample.
`--warmup 0` still executes one untimed calibration call to choose a batch size.

Only the prepared algorithm API call is timed. Downloading, FITS parsing, JSON
decoding, subprocess startup, imports, and output summaries are excluded. Allocation,
fresh corrector construction, model fitting, and natural garbage collection inside
the call remain included. No forced GC runs between samples. The last measured output
stays live for a small workload summary. A separate fresh execution produces full
scientific output columns for validation after all timing samples have finished.

TypeScript calls the production numerical modules directly in **native Bun**. It
does not time the `AstroEngine` result-copy boundary or browser workers. Lightkurve
calls the installed package's actual APIs in **native CPython**. These measurements
are not predictions of browser/WASM performance.

The runner defaults to one numerical thread and sets BLAS/OpenMP, Rayon, and Go
thread environment controls consistently. `--threads` changes that policy. Native
library/version metadata and the actual thread environment are recorded; runtime
implementations remain responsible for honoring their relevant controls. Avoid
other heavy work during measurement and use repeated runs when evaluating changes.

Some existing APIs perform different work:

- TypeScript BLS ports Astropy's fast likelihood search with ten phase bins per
  shortest duration, explicitly reproducing the reference ARM64 native build's
  contracted multiply-add operations. Native Lightkurve wraps Astropy's BLS.
  Other native build/compiler policies may still differ in their last bits.
- TypeScript Lomb–Scargle follows Lightkurve's equal-weight amplitude normalization
  and Astropy 8's fast low-rank NUFFT method. FFT/reduction implementations can
  still differ at floating-point precision. Both search the same grid; native
  fast LS reverses that period set to meet its ascending-frequency requirement.
- TypeScript outlier removal returns a rejection mask. Native
  `LightCurve.remove_outliers(return_mask=True)` also constructs a filtered curve.
- Native PRF uses actual `KeplerPRF`, `TPFModel`, and `TPFModel.fit` sequentially.
  Lightkurve 2.6.0's `PRFPhotometry.run(parallel=False)` calls the removed
  `itertools.imap`. Calibration/model construction from resident arrays is timed;
  calibration file IO and multiprocessing startup are excluded on both sides.
  Both initialize each frame from priors by default. TypeScript additionally
  estimates flux uncertainties and supports opt-in warm starts; native
  `TPFModel.fit` returns no uncertainties.
- SFF receives the same fixed SAP flux/centroids prepared outside timing. CBV
  correction receives real aligned basis vectors without network activity.

Read the case/provider notes alongside timing results. Faster API execution does
not imply equal scientific outputs or accuracy.

For broader operation-level evidence and known counterexamples, see
[the Rust algorithm parity assessment](algorithm-parity.md). The timing cases
alone do not establish parity across the supported parameter space.

## Scientific output checks

Every provider reloads its input and runs the operation once outside timing.
Stochastic operations reset to `case.options.random_seed` (42 by default), so the
validation result does not depend on the number of warmup or measured invocations.
Native flatten requests its additional trend output only during this validation run;
native fold carries an extra source-index column only during validation.

The default reference is `lightkurve` when selected, otherwise the first selected
provider. Use `--reference-provider <selected-id>` to change it. Each other version
is compared to that reference; if all match the reference they match one another.
A mismatch identifies disagreement with the reference, not which algorithm is correct.
Single-provider runs explicitly report `not-compared`, never `exact`.

By default, all deterministic cases (SAP, PLD, SFF, CBV, fold, outliers, BLS, plus
any unlisted field or new case) use **zero-tolerance exact numeric equality** with
no rounding. Storage dtypes are excluded; a float32 value promoted to float64 compares
using its exact represented value. Signed zero and infinity signs are preserved;
matching NaNs compare equal. Periodogram columns are sorted together by ascending
period because native fast LS emits the shared grid in reverse order. Duplicates
retain their order.

Six composed/solver/FFT/spline-backed cases declare explicit per-field numerical tolerances
(checked via `|a - b| <= atol + rtol * max(|a|, |b|)`, never permitting nonfinite
mismatches) and/or allowlisted optional fields in `benchmark_cases.py`
(`BENCHMARK_CASES` / `CASE_VALIDATION_POLICIES`, emitted into and overridable via
`manifest.cases[].validation`):

| Case                         | Tolerated fields                                                                                                                                | Optional fields | Rationale                                                                                                                     |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `transit-pi-mensae-tutorial` | Each stage’s `flux` (`atol=5e-8`), unbinned `fluxError` (`atol=5e-12`), binned `fluxError` (`atol=3e-12`), bin midpoint `time` (`atol=1e-12` d) | —               | Source float32/SciPy flatten roundoff; all source indices, folding phases, bin counts, lineage, period and epoch remain exact |
| `bin-pi-mensae-5min`         | Bin midpoint `time` (`atol=1e-12` d)                                                                                                            | —               | Astropy midpoint arithmetic; flux, errors and bin lineage remain exact                                                        |
| `lomb-scargle-tess-grid1024` | `power` (`rtol=1e-12`, `atol=1e-13`); `period` is exact                                                                                         | —               | PocketFFT / BLAS / `libm` moment roundoff in Astropy 8 LRA NUFFT                                                              |
| `flatten-tess-window101`     | `flux`, `fluxError`, `trend` (`rtol=1e-11`, `atol=1e-12`)                                                                                       | —               | SciPy LAPACK `dgelsd` Savitzky–Golay and convolution/reduction roundoff                                                       |
| `flatten-tess-window301`     | `flux`, `fluxError`, `trend` (`rtol=1e-10`, `atol=1e-12`)                                                                                       | —               | SciPy unscaled Vandermonde `dgelsd` error (~1,645× larger than TS solve)                                                      |
| `prf-kepler-powell8`         | `flux` (`rtol=1e-6`, `atol=1e-2`), `fluxError` (`rtol=1e-5`, `atol=1e-2`)                                                                       | `fluxError`     | FITPACK spline / `libm` `log` perturbations in Powell; native `TPFModel.fit` omits `fluxError`                                |

Optional fields are skipped only when absent from one side (recorded explicitly in
`skippedOptionalFields`); when both providers emit an optional field (e.g. comparing
TypeScript against a future Rust PRF provider), it is still validated. Pass
`--strict-exact` to `benchmark.py run` to override all per-case tolerances and
optional-field allowlists back to zero-tolerance bitwise equality on every case.

The scientific output contract is:

| Operation        | `validationOutput.fields` columns                                                                                                                                                      |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SAP              | `flux`, `fluxError`, `centroidCol`, `centroidRow`                                                                                                                                      |
| PLD, SFF, CBV    | `flux`, `fluxError`                                                                                                                                                                    |
| PRF              | `flux`; `fluxError` is allowlisted optional because native `TPFModel.fit` omits it                                                                                                     |
| Flatten          | `flux`, `fluxError`, `trend`                                                                                                                                                           |
| Fold             | `time` (phase in days), `originalTime`, `flux`, `fluxError`, `sourceIndices`, `period`, `epoch`                                                                                        |
| Bin              | `time`, `flux`, `fluxError`, `counts`, `memberOffsets`, `memberSourceIndices`, `binStart`, `binSize`                                                                                   |
| Transit workflow | `flattened.*`, `masked.*`, `clipped.*`, `folded.*` (`time`, `flux`, `fluxError`, `sourceIndices`); `folded.originalTime`; scalar `period`, `epoch`; all bin columns prefixed `binned.` |
| Outliers         | `mask` (1 means rejected)                                                                                                                                                              |
| BLS              | `period`, `power`, `transitTime`, `duration`                                                                                                                                           |
| Lomb–Scargle     | `period`, `power`                                                                                                                                                                      |

Scalar `period`/`epoch` values use one-element arrays. Flux/time units follow the
existing case APIs (days for time/period and e-/s for unnormalized flux). Input
metadata, storage dtypes, implementation-specific diagnostics, and runtime metadata
are excluded. Non-allowlisted missing or additional scientific fields, different
lengths, nonfinite mismatches, and any value exceeding its policy bound are flagged
as `mismatch`. Missing required columns, invalid values, failed validation
executions, and failed/unsupported providers report `unavailable`.

## Reports

`run` prints the absolute report path, normally
`.cache/astro-benchmark/runs/<timestamp>-<pid>.json`. Use `--output` for another
ignored or external JSON path. Every provider/case has a separate `results[]` entry:

- `results[].samples[].totalMs`, `.iterations`, and `.msPerIteration` record each
  measured batch and its mean time per invocation.
- `results[].summary.medianMs`, `.meanMs`, `.minMs`, `.maxMs`, and `.p95Ms` summarize
  **sample means**. `.p95Ms` is nearest-rank across those means, not individual-call
  tail latency; five samples are exploratory, not a statistically precise tail.
- `results[].setupMs`, `.warmupMs`, and `.calibrationMs` are excluded from measured
  samples. `.wallMs` includes the complete provider subprocess lifetime.
- `results[].provider` identifies code/package/runtime versions;
  `.output` is a small workload summary. `.validationOutput.fields` saves the full
  columns from the separate validation execution in the ignored local report.
- `results[].validation.status` is `reference`, `exact`, `within-tolerance`,
  `mismatch`, or `unavailable`. `.validation.differences[]` identifies each failing
  field, missing field, length mismatch, mismatch count, and first differing index;
  `.validation.toleratedFields[]` records exact `differingCount`, `maxAbsDiff`, and
  `maxRelDiff` for fields that passed within configured bounds;
  `.validation.skippedOptionalFields[]` records allowlisted one-sided optional fields.
  `.validationError` preserves a provider's validation-execution error without
  discarding successful timing samples.
- `results[].status` is `ok`, `unsupported`, or `error`; `.error`, `.reason`, and
  `.stderr` retain diagnostics. Failed/unsupported results never publish timings.

`configuration` records measurement options, `strictExact`, selected case/provider
IDs, and thread controls. `environment` records OS/architecture/Git state.
`manifest.sha256` and `datasets[].sha256` bind the exact local inputs.
`configuration.referenceProviderId` records the comparison reference. `validation[]`
summarizes each case, its resolved `.policy`, and each compared provider ID/version;
`validationCounts` counts cases by comparison status (`exact`, `within-tolerance`,
`mismatch`, `unavailable`, `not-compared`). `counts` separately counts timing cells.
The CLI exits zero when all cases are `exact`, `within-tolerance`, or `not-compared`
with no errors, and exits nonzero for `mismatch`, `unavailable`, failed timing cells,
or if no supported measurement succeeded. Reports retain all completed measurements,
including timings for differing outputs.

## Add or edit benchmark cases

Benchmark cases, dataset-derived option builders (`prf_priors`, `period_options`,
`fold_options`), and per-case validation policies live together in
`benchmark_cases.py` (`BENCHMARK_CASES`).

1. Add or edit an entry in `BENCHMARK_CASES` (omit `validation` to keep
   zero-tolerance exact equality; add `validation` only for documented
   solver/FFT/spline tolerances or one-sided optional fields).
2. Keep `benchmark_cases.py` module-level imports stdlib-only (import `numpy`
   lazily inside dataset-derived helpers) so `benchmark.py` continues to run
   under standard Python.
3. Run `bun run benchmark:astro:prepare` (offline) to regenerate
   `.cache/astro-benchmark/manifest.json`; cached dataset JSONs and receipts are
   reused unchanged because dataset preparation only hashes `prepare_data.py`.

## Add a new benchmark operation

1. **Case catalog (`benchmark_cases.py`):** Add one or more entries to
   `BENCHMARK_CASES` (and option builder / `validation` policy if needed).
2. **Output contract (`benchmark_validation.py`):** Add the operation's required
   scientific columns to `REQUIRED_FIELDS`.
3. **TypeScript provider (`typescript-provider.ts` and
   `typescript-validation.ts`):** Register the operation in
   `typescriptBenchmarkOperations`, `prepareTypeScriptBenchmark()`,
   `summarizeTypeScriptOutput()`, and `canonicalTypeScriptOutput()`.
4. **Native Lightkurve provider (`lightkurve-provider.py`):** Register the
   operation in `OPERATIONS`, `prepare_callable()`, `canonical_output()`, and
   `summarize_output()`.
5. **Prepare & verify:** Run `bun run benchmark:astro:prepare`,
   `bun run benchmark:astro:test`, and `bun run benchmark:astro run --case <id>`.

## Add a new benchmark dataset

1. **Source product or calibration:** Reuse an existing pinned MAST product in
   `scripts/lightkurve-parity/products.json` (which already pins `kepler-tpf`,
   `k2-tpf`, `kepler-lc`, `k2-lc`, `tess-tpf`, `tess-lc`, `tess-qlp`, and
   `tess-cutout`), or add a new pinned entry to `products.json` / an auxiliary
   STScI calibration entry to `CALIBRATIONS` in `prepare_data.py`.
2. **Dataset extraction (`prepare_data.py`):** Include the source ID in the
   `sources` acquisition loop and add a `(dataset_id, kind, source_id, count)`
   tuple to `definitions` in `prepare()`.
3. **Wire schema (only if adding a new `kind` or field):** Extend `sample_rows()`
   and `data_base()` in `prepare_data.py`, update the TypeScript decoder/types in
   `benchmark-data.ts`, and consume the new field in `lightkurve-provider.py`.
4. **Cases & tests:** Reference the new `datasetId` from `BENCHMARK_CASES` in
   `benchmark_cases.py`, and add a matching synthetic entry to the `datasets`
   dictionary in `test_benchmark_validation.py`
   (`test_build_cases_resolves_options_and_emits_isolated_validation_policies`).
5. **Prepare & verify:** Run `bun run benchmark:astro:prepare --download` if
   fetching a new raw FITS/calibration file (or offline
   `bun run benchmark:astro:prepare` if the raw source is already cached), then
   run `bun run benchmark:astro:test`.

## Add Rust, Go, WASM, or another implementation

Copy `providers.json` and register another provider with an argument array, for
example an already-built Rust executable:

```json
{
  "schemaVersion": 1,
  "providers": [{ "id": "rust", "command": ["target/release/astro-benchmark-provider"] }]
}
```

Then run `benchmark.py run --registry /path/to/providers.json --provider rust`.
Commands run from the repository root without a shell; build/compile ahead of time.
No Python orchestrator branching or changes to the case catalog are needed.

`benchmark-protocol.ts` defines the language-neutral protocol. A provider reads one
JSON request from stdin, measures one case, and writes exactly one JSON response
to stdout; logs belong on stderr. The request supplies `.case`, absolute
`.datasetPath`, `.warmup`, `.samples`, `.minSampleMs`, and `.maxBatchIterations`.
The provider must echo `.case.id` as response `.caseId`, use its registered
`.provider.id`, declare `.provider.version` and `.provider.runtime`, and return
the required sample/summary fields. After timing, reload inputs/reset the RNG and
return `.validationOutput: {schemaVersion: 1, fields: {...}}` using the operation's
scientific columns above. Columns are arrays of unrounded JSON numbers; encode
NaN/infinities/negative zero using the string tokens `"NaN"`, `"+Infinity"`,
`"-Infinity"`, and `"-0"`. Never serialize them as null or round numeric values.
If only validation fails, keep the timing result and return `.validationError`.
Providers omitting validation output are explicitly flagged `unavailable` during
cross-version comparison. Unsupported operations return `unsupported`
with `.reason`. Errors return `error` with `.error`; never substitute no-op timings.

Dataset arrays use `{ "dtype": "float32|float64|int32|uint32", "values": [...] }`.
Floating-point missing values use JSON null, which providers decode as NaN.
`benchmark-data.ts` documents and validates the TypeScript view; `prepare_data.py`
produces the matching native wire data. Future providers should keep decoding and
runtime initialization outside timing and state any extra implementation boundary
in their response notes.

## All existing Rust parity suites

The [operation index](../../docs/lightkurve-operations-index.md) and
[algorithm assessment](algorithm-parity.md) distinguish scientific parity from
runtime availability and list the exact scope of each operation. Every existing
Rust algorithm/helper/composition has an independent fresh-Lightkurve oracle.

```sh
# Explicit network preparation only for missing pinned inputs; macOS backend.
bun run parity:rust:all --native-accelerate --download
# Subsequent complete runs are offline.
bun run parity:rust:all --native-accelerate
# Select one operation; bin includes both raw-kernel and prepared-provider suites.
bun run parity:rust:all --native-accelerate --operation bin
```

The runner builds the provider, shared bin/helper binding, and matching trace
observers before testing. It runs each suite in a fresh process with one numerical
thread, rejects missing suites/reports and explicit failed parity gates, and writes
`.cache/astro-benchmark/rust-parity/summary.json` plus per-suite receipts. Override
`--report-dir` for another ignored destination. No reference outputs are supplied
to production algorithms, and no download happens in timed scientific calls.

`--native-accelerate` explicitly selects public system Accelerate primitives for
seeded covariance sampling, weighted reductions/Gram products, and SciPy-compatible
SG filtering; binaries make no runtime Python/Lightkurve calls. The default remains
portable. Portable PLD/SFF/CBV seeded uncertainty basis differences and the portable
identity-filter preprocessing counterexample remain disclosed; a complete portable
run is not an all-green parity claim. Binning, folding, clipping, and both LS
profiles have their own successful evidence. Browser/WASM integration beyond the
registered bin operation remains a separate migration gate.

## Native Rust and Python ports

An optional registry, `native-providers.json`, adds `rust` and `python-fast` to the
existing TypeScript and Lightkurve providers. These implement the known-period
transit workflow, binning, PLD, SFF, CBV, flatten, BLS, and Lomb–Scargle.
Other operations report `unsupported`; select the
implemented cases explicitly. These providers retain native benchmark timing boundaries. Binning now shares
its Rust kernel with the browser WASM adapter; see [shared runtimes](../../docs/shared-scientific-runtimes.md).

Build using Rust/Cargo and the Python interpreter used for benchmarks:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py
bun run benchmark:astro run --registry scripts/astro-benchmark/native-providers.json --case '*pi-mensae*' --case '*pld*' --case '*sff*' --case '*cbv*' --case '*flatten*' --case '*bls*' --case '*lomb-scargle*'
```

`build_native.py` builds the standalone executable and the exported PyO3 ports in
`python-fast-provider/ops/*/native/` (bin uses `crates/astro-python/`), installing extensions in each operation's
ignored `.fast/lib/` directory. Cargo lockfiles pin dependencies. Use
`--operation <name> --python-only` to rebuild one extension. No fast-anything
recording cache or previously built binaries are required for this build.

Except for the hand-written bin/selection/folding helpers and transit composition,
the Python hot paths were ported and replay-verified with
[fast-anything](https://github.com/EL4CTEO/fast-anything) 0.9.0. Each operation
retains its original Python implementation, `workload.py` recording harness, and
exported native source. For further port development, run fast-anything's
`scan`, `port`, `verify`, `enable`, and `bench` commands from that operation's
directory. Its local state and recordings are ignored. The saved native source
is the reproducible build input; re-export any verified port changes there.

Binning uses a hand-written PyO3 binding over the shared, std-only
`crates/astro-lightcurve/` crate, which also supplies the standalone Rust provider.
The crate owns equal-duration reductions, selection/clipping helpers, and compensated folding; it does
not depend on Lightkurve or Python. The Python reference remains in
`python-fast-provider/ops/bin/bin_core.py`. To build and verify just binning:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation bin
bun run benchmark:astro:bin:test
bun run benchmark:astro run --registry scripts/astro-benchmark/native-providers.json --case bin-pi-mensae-5min --samples 5 --warmup 2
```

The bin tests require the compiled extension and fail if it is missing. They cover
Astropy boundary precedence, gaps, duplicate times, nonfinite measurements, missing errors,
invalid inputs, exact cadence membership, and the full checked-in Pi Mensae
Sector 1 fixture. The four-provider benchmark independently checks native
Lightkurve output using the existing case policy. Known-period folding and
float64 input preparation happen outside timing for every provider. The
`python-fast` bin response identifies the hand-written binding with
`results[].provider.version` with `0.1.0-pyo3+` followed by the kernel/binding identity for binning and the transit workflow.

`python-fast` times the Python API including Python-to-Rust list conversion;
`rust` times the Rust operation directly. Both exclude process startup and JSON
decoding. `FAST_ANYTHING_DISABLE=1` explicitly selects the original Python
implementation and marks `results[].provider.version` with `-purepy`. Otherwise
missing native extensions produce an error rather than silently falling back.
Neither provider changes `manifest.cases[].validation` or benchmark tolerances.

Benchmark evidence is summarized in [native-results.md](native-results.md). Compact
historical snapshots live under `results/<UTC-start-time>-native-comparison.json`;
their `startedAt` and `completedAt` fields come from the original run. Preserve
configuration, dataset hashes, runtime versions, unrounded timing samples, and
validation summaries there. Keep full scientific arrays and raw reports in ignored
`.cache/`, and compiled outputs in ignored `target/` or `.fast/` directories.
Commit messages do not need dates; Git supplies commit timestamps.

## Pi Mensae tutorial workload

```sh
bun run benchmark:astro:prepare
bun run benchmark:astro run --case '*pi-mensae*' --samples 5 --warmup 1
```

`transit-pi-mensae-tutorial` uses the benchmark composition operation
`workflow.transit`: flatten at 1001 cadences → exclude 1346–1350 days → clip at
6σ → fold at period 6.27 days / epoch 1325.504 → bin at five minutes. All five
stages are timed and returned. Quality selection and FITS/JSON parsing happen
before timing. This composition calls production numerical APIs directly; it
is not a new AstroEngine operation or a timed period search. The untimed check
validates all stages, including exact cadence membership and bin counts.

`bin-pi-mensae-5min` measures only production binning. Known-period folding of
the same float64, unflattened PDC values is prepared outside timing. It is a
standalone operation workload, not the tutorial’s final normalized curve.

Both Pi Mensae cases are implemented by all four providers. Build and verify the
native versions, then measure them sequentially against the same Lightkurve reference:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation transit
bun run benchmark:astro:pi-mensae:test
bun run benchmark:astro run --registry scripts/astro-benchmark/native-providers.json --case '*pi-mensae*' --samples 7 --warmup 2 --output .cache/astro-benchmark/pi-mensae-native.json
```

`--operation transit` builds the standalone Rust provider and both existing
`flatten` and `bin` PyO3 extensions, without duplicating their kernels. The Rust
workflow calls its existing flatten API, then the shared native selection,
clipping, folding, and binning functions. The Python workflow calls the existing
compiled flatten function, then the shared compiled helpers exposed by the bin
extension. Every scientific stage and all stage-output construction are inside
the workflow's measured callable, including Python list extraction and result
construction between PyO3 calls. JSON decoding, quality selection, and preparing
resident inputs are outside timing. Standalone binning still prepares folding
outside timing. Neither case runs a period search.

Native workflow tests require compiled extensions and compare all 27 scientific
fields against fresh Lightkurve output from the checked-in official FITS fixture.
They also verify exact cadence membership, inclusive exclusion bounds, iterative
clipping, stable folding, empty/invalid inputs, and that preparation performs no
scientific stages. The ordinary benchmark infrastructure tests cover complete
stage serialization and reject a Python function labeled as a native helper.

Input descriptors optionally carry `byteOrder` (`">"`, `"<"`, `"="`, or `"|"`).
Native NumPy inputs preserve this storage metadata when retaining source dtypes;
TypeScript decodes the exact numerical values into host typed arrays. Preserving
FITS `>f4` matters: SciPy’s Savitzky–Golay filter converts that dtype to float64,
whereas host-endian float32 stays float32. Dropping the byte order changes the
native reference’s intermediate precision. The native-adapter regression test
compares its result against reading and processing the original FITS directly.
Rust and PyO3 preserve the exact represented source values before float64
computation, following the frontend numerical contract. They do not reinterpret
JSON numbers as raw host-endian FITS bytes or substitute precomputed stage results.

See the [Pi Mensae parity suite](../lightkurve-parity/README.md#pi-mensae-transit-pipeline)
for the corresponding real Studio worker replay. See [browser debugging](../../docs/browser-debugging.md)
for the separate browser transport, chart, screenshot, and UI checks.
