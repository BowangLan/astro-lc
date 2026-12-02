# Shared scientific runtimes

Scientific source code belongs outside the benchmark harness. Runtime bindings call
shared kernels; benchmark adapters own fixture decoding, preparation, timing, and
validation serialization. The browser continues to execute locally in workers.

## Current implementation

The root `Cargo.toml` and `Cargo.lock` own the shared Rust workspace:

- `crates/astro-lightcurve/`: dependency-free binning, compensated folding,
  selection/clipping, and post-flatten transit composition. Existing arithmetic
  moved unchanged from `scripts/astro-benchmark/astro-lightcurve-rs/`.
- `crates/astro-numerics/`: shared numerical kernels, relocated without arithmetic
  changes from `scripts/astro-benchmark/astro-numerics-rs/`.
- `crates/astro-wasm/`: thin wasm-bindgen binning binding. It depends on
  `astro-lightcurve`; its dependency graph does not include PyO3.
- `crates/astro-python/`: thin PyO3 bin/fold/transit binding, moved from
  `python-fast-provider/ops/bin/native/`. Its historical Python module name is
  retained for existing benchmark callers. Host-specific linker flags live only
  in this crate's `.cargo/config.toml`.
- `scripts/astro-benchmark/rust-provider/`: native CLI, benchmark protocol,
  timing, and the operations still awaiting extraction. Its executable is now
  `target/release/astro-benchmark-rust`.

`packages/astro-wasm/` owns generated JS, declarations, `.wasm`, and notices.
`apps/web` declares a workspace dependency on this package. Turbo builds it before
frontend builds, typechecks, and root development startup. Generated files are
ignored; they are reproducibly generated from source and lockfiles.

The browser adapter is
`apps/web/src/lib/astro/implementations/rust-wasm/rust-wasm-implementation.ts`.
It advertises only `AstroImplementation.operations["lightcurve.bin"]`.
`AstroImplementation.initialize()` imports the bindings and fetches the emitted
WASM asset on first execution. Binding result getters copy arrays out of linear
memory, and the adapter always frees its result handle. `AstroEngine` snapshots
results before another job. Disposal drops adapter references; terminating the
worker releases its module and linear memory. Synchronous WASM is not preemptible;
engine cancellation suppresses queued work and late results.

`FoldedFluxResult.execution` records each actual engine invocation. The debug
report exposes this as `folding.execution`; it is derived execution provenance,
not a saved scientific-method setting. `BinnedLightCurve.memberOffsets` and
`.memberSourceIndices` retain many-to-one observation-cadence membership.

## Build and select

Install rustup first. `rust-toolchain.toml` pins Rust 1.100.1. Once per machine:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
```

From the repository root:

```sh
bun install --frozen-lockfile
bun run build:wasm
bun run check
bun test apps/web/tests
bun run build
```

Root `bun run dev` builds the package before starting Vite. For direct Vite usage,
run `bun run build:wasm` first. TypeScript remains the default. Explicitly select
Rust binning for a development session or production build:

```sh
VITE_ASTRO_BIN_IMPLEMENTATION=rust-wasm bun run dev
VITE_ASTRO_BIN_IMPLEMENTATION=rust-wasm bun run build
```

Only `typescript`, `rust-wasm`, or an unset value are accepted. Unknown selections
fail explicitly. `AstroExecutionProvenance.implementationId` is `rust-wasm` for
Rust binning, while `.implementationVersion` names the kernel and binding versions.
The loaded artifact version must match the adapter's expected version. Bump the
owning crate/binding versions when their scientific behavior or contract changes.
Native `results[].provider.version` and the PyO3 bin/transit provider version also
record the shared kernel identity.

## Verification

```sh
cargo test --locked
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation bin
bun run benchmark:astro:bin:test
bun run benchmark:astro:test
bun run test:wasm
bun run test:browser:wasm
bun run test:browser:wasm:production
```

`test:wasm` builds the ignored artifacts before running `packages/astro-wasm/tests/`. The regular frontend tests do not require generated WASM files. The WASM tests execute the compiled artifact, checking missingness, Astropy boundary precedence, fractional
edges, lineage, errors, lazy initialization, memory growth, transfer ownership,
cancellation, and disposal. Numeric comparisons treat NaN as missing rather than
requiring identical NaN payload bits.

`test:browser:wasm` runs the real Studio Pi Mensae fixture and chart assertions
with Rust binning selected; `folding.execution` must identify `rust-wasm`.
`test:browser:wasm:production` builds with Rust selected, then checks the emitted
folded-flux worker in Chromium, including lazy asset fetch, HTTP status, MIME type,
numerical results, and execution identity. Production test evidence lives under
`artifacts/wasm-production/`; Studio evidence lives under `artifacts/browser-debug/`.
Production notices include scientific upstream notices and binding-runtime notices.

Standalone bin folding remains outside benchmark timing; transit folding remains
inside workflow timing. No benchmark validation policies or tolerances changed.
Native numerical evidence does not establish WASM equality for other operations.

## Independent native parity profile

[The operation index](lightkurve-operations-index.md) now links fresh independent
Rust evidence for every existing numerical operation and helper. Run
`bun run parity:rust:all --native-accelerate` on the supported macOS environment
(`--download` explicitly prepares missing pinned samples). The native feature
uses declared public system Accelerate primitives; it does not link Python or
consume reference-output arrays. General inverse/SVD/BLAS calls use the documented
NEWLAPACK ILP64 API; the SciPy-compatible SG component records its LP64 DGELSD ABI.
The portable default and its seeded-covariance/preprocessing limits stay explicit.

Native numerical parity does not register the remaining operations in the browser.
`FoldedBinInput.time_parts` is retained internally through native bin preparation
and transit composition. Public float64 transport alone cannot preserve all native
TimeDelta state; future browser fold/composition adapters must define that precision
contract, as well as the ordinary scalar metadata and lineage gates below.

## Remaining migration and contract gates

This is the first complete integration milestone, not completion of all runtimes.
The full operation inventory remains:

| Operation                      | Canonical/current scientific source                                      | Native/PyO3 reuse                                    | Browser WASM status                     |
| ------------------------------ | ------------------------------------------------------------------------ | ---------------------------------------------------- | --------------------------------------- |
| `lightcurve.bin`               | `crates/astro-lightcurve/src/bin.rs`                                     | Both use shared crate                                | Implemented and verified                |
| Folding and selection helpers  | `crates/astro-lightcurve/src/fold_input.rs`, `transit.rs`                | Both use shared crate                                | Not registered                          |
| `workflow.transit`             | Shared post-flatten composition plus provider flatten                    | Shared composition; separate flatten ports           | Benchmark workflow, no engine operation |
| `lightcurve.flatten`           | `rust-provider/src/ops/flatten.rs`; separate PyO3 numerical source       | Consolidation pending                                | Not registered                          |
| `correctors.pld`               | `rust-provider/src/ops/pld.rs`                                           | PyO3 currently imports provider source via `#[path]` | Not registered                          |
| `correctors.sff`               | `rust-provider/src/ops/sff.rs`                                           | PyO3 currently imports provider source via `#[path]` | Not registered                          |
| `correctors.cbv`               | `rust-provider/src/ops/cbv.rs`; separate PyO3 numerical source           | Consolidation pending                                | Not registered                          |
| `periodogram.bls`              | `rust-provider/src/ops/bls.rs`; separate PyO3 numerical source           | Consolidation pending                                | Not registered                          |
| `periodogram.lomb-scargle`     | `rust-provider/src/ops/lomb_scargle.rs`; separate PyO3 numerical source  | Consolidation pending                                | Not registered                          |
| Upstream Lightkurve operations | `scripts/astro-benchmark/lightkurve-provider.py`, `transit_reference.py` | Native CPython oracle                                | Pyodide feasibility unproven            |

Provider paths in this table are relative to `scripts/astro-benchmark/` unless
explicitly rooted at `crates/`. Each remaining Rust operation needs typed library
inputs/options/results independent of `BenchmarkDataset`, `OpOutput`, and JSON.
PLD/SFF source inclusion must become crate dependencies. Separate numerical ports
need baseline comparisons and a canonical-kernel decision before consolidation;
any temporary divergence needs its own identity and explicit resolution criterion.

Registration requires full browser result contracts, not only benchmark arrays:

- `LightCurveData.sourceIndices`, `.timeMetadata`, `.fluxUnit`, and scalar precision
  must have deterministic rules for preserving or deriving values.
- Correction `AstroOperationResults[operation].diagnostics` must come from the
  selected kernel. Do not invent missing diagnostics or rerun TypeScript to obtain them.
- `AstroPeriodogramResult.bestIndex`, `.weighting`, `.warnings`,
  `.powerNormalization`, `.powerUnit`, and candidate arrays must be supported.
- Every request option must be supported or explicitly rejected, including
  `AstroOperationRequests["periodogram.bls"].options.flatten`,
  `.excludeTimeRanges`, and `.outlierSigma`.

The future `python/astro_lightkurve/` package should accept in-memory data with
explicit units/time metadata and call pinned upstream Lightkurve. Native CPython
and Pyodide must import the same versioned package; CPython PyO3 is a separate
binding path. Current SAP/PLD benchmark calls read `data["sourceFitsPath"]`; that
filesystem adapter cannot become a browser contract. A pinned Pyodide dependency
closure and real upstream operation, including in-memory TPF construction for
SAP/PLD, must be demonstrated before advertising those browser capabilities.
No Python/WASM compatibility is claimed by this milestone.
