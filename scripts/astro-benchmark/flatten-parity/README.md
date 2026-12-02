# Native Rust flatten numerical parity

The independent suite supports **numerical scoped parity** with Lightkurve 2.6.0
`LightCurve.flatten(return_trend=True)` for the existing Rust contract: distinct
sorted finite day timestamps, float64 computation over finite/NaN flux, nonzero
finite trends, odd windows 3–1001, polynomial orders 0–5 below the window,
iterations 1–20, positive sigma, and positive/null gap tolerance. The sampled
parameter grid is not an exhaustive Cartesian proof over every accepted value.
Explicit `mask` and alternate SciPy filter modes are unsupported and now rejected
rather than silently ignored.

The [saved report](evidence.json) covers 163 successful array comparisons:
42 full real Kepler/K2/TESS SAP/PDC cases, 72 seeded noisy/transit/outlier/gap cases,
33 window/order domain-edge combinations, 12 short/constant cases, one float32
source promoted explicitly to float64, and three initial clipping thresholds at
and one ULP around the native boundary. Ten additional empty/all-NaN/invalid-option
checks assert rejection. Raw source URLs/checksums and exact selection policy
are saved in `sources[]` and `selection`.

Tests execute the standalone Rust provider, then a separate trace observer which
compiles the same production source. `run_with_trace()` only observes row indices,
segment ranges, and selected interpolation anchors; normal `run()` requests no
trace allocation. The oracle executes the installed actual Lightkurve method.
An instrumentation wrapper around its actual `interp1d` call records the live
method's masks/segments/anchors; the tests do not reconstruct the native algorithm
in a second Python implementation. Public outputs from the trace and untraced
providers must match exactly. All nondegenerate cases require exact per-iteration
fit membership, including the threshold-adjacent tests. An early-stopped Rust
iteration must match every remaining repeated native iteration.

## Precision budget and strict diagnostic

Historical benchmark policies remain unchanged: `rtol=1e-11, atol=1e-12` for
`validationOutput.fields.flux`, `.fluxError`, and `.trend`. Most new cases also
satisfy that strict budget. At long windows/high orders, SciPy's _unscaled_
Vandermonde least-squares coefficient solve has measurable DC-gain roundoff,
whereas Rust's scaled orthogonal projection preserves the mathematical gain more
accurately. For instance, this affects window 1001/order 2 and window 101/orders
4–5; the suite preserves these cases and records strict-budget exceedances.

For the new domain (`window > 301` or `order >= 4`), tests derive an additional
input-independent linear-operator budget. An 80-digit Decimal solve computes the
mathematical projection coefficients. With native SciPy coefficients `c_native`
and high-precision coefficients `c_exact`,

`abs((c_native - c_exact) dot flux) <= ||c_native - c_exact||_1 * max(abs(flux))`.

That coefficient L1 distance is computed from the filter definition, not from
observed Rust/reference output discrepancies. The bound is multiplied by the
actual interpolation/extrapolation absolute-weight sum, then propagated through
flux/trend or error/trend division using the exact difference-of-reciprocals
identity. The original strict budget covers the remaining projection/reduction
roundoff. Tests require identical NaN/infinity patterns, exact nondegenerate fit
memberships, and residuals within this derived bound. There is no general
post-hoc tolerance widening or clipping-mask exemption.

Each `cases[].fields.<field>` records `.maxAbsDifference`,
`.maxAllowedAbsoluteDifference`, `.maxScaledDifference`, and
`.strictBudgetExceededCount`; `cases[].coefficientOperatorL1Error` records the
conditioning term. `cases[].fitMembership` and `.fitIterationsCompared` record
the independently executed fit-mask checks. For the default portable backend this is numerical agreement, not bitwise
replication of SciPy's solver artifacts.

## Portable zero-variance counterexample

With the default portable backend, a constant length-101 curve at window 101
has no physical residual spread.
SciPy's coefficient roundoff creates a spurious center residual, so its first
internal clipping mask differs from Rust's mathematically exact projection.
The test explicitly requires this internal difference to remain observable under
`cases[].fitMembership = "constant-roundoff-counterexample"`, records differing
iterations, and requires all public flux/error/trend arrays to satisfy the
**original strict budget with no conditioning allowance**. This disclosure is not
an exact internal-trace parity claim. All other saved cases require exact traces.

Excluded: arbitrary explicit masks, alternate SciPy filter kwargs, singleton or
one-anchor interpolation, zero/nonfinite trends, nonfinite timestamps, infinite
flux, and native host-float32 intermediate arithmetic. FITS/float32 source values
are preserved numerically then promoted to float64 before both kernels; they are
not compared to a different float32 filtering contract. Empty/all-NaN inputs are
validated as rejections rather than successful scientific arrays. Browser/WASM
flatten integration is separate and is not established by these native tests.

## Optional native Accelerate filtering

`--features native-accelerate` selects
`crates/astro-numerics/src/native_savgol.rs` for the same supported window/order
domain. It generates coefficients with the actual public Accelerate NEWLAPACK
**LP64** DGELSD ABI used by the pinned SciPy build. This component ABI is separate
from the NumPy-compatible ILP64 primitives identified by
the `response.provider.version` suffix
`"+apple-accelerate-newlapack-ilp64"`.
The operator builds its unscaled centered Vandermonde matrix, solves the scaled
edge polynomial fits, and applies SciPy's coefficient symmetry test and
convolution accumulation order. It never invokes Python or loads venv libraries.
Shapes and LAPACK workspaces are bounded; unsuccessful queries/solves return an
operation error.

The native flatten path also uses NumPy's pairwise reductions for clipping
statistics. The constant-101 case must then match every reference fit membership;
`cases[].fitMembership = "exact"` records that closure. Public arrays retain the
same strict and derived budgets, including `cases[].fields.<field>.strictBudgetExceededCount`.
The native path does not establish universal bitwise filtering parity; exact
identity-window flatten→BLS acceptance is checked separately in the BLS suite.

The algorithm sources are pinned to SciPy commit
`e4e854eaa8f18d807cd3496028e257e36caa93cc`, linked in the Rust file header.
`crates/astro-numerics/SCIPY-LICENSE` and `SCIPY-NDIMAGE-LICENSE` preserve the
BSD-3-Clause notices. Results remain scoped to the recorded host Accelerate,
SciPy and NumPy versions. Browser/WASM still uses the portable implementation.

## Reproduce

From the repository root:

```sh
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml
cargo build --release --locked --manifest-path scripts/astro-benchmark/flatten-parity/trace-provider/Cargo.toml --target-dir .cache/flatten-parity-trace-target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/flatten-parity/test_flatten_lightkurve_parity.py --download
# Later runs are offline; --report is optional.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/flatten-parity/test_flatten_lightkurve_parity.py --report .cache/astro-benchmark/flatten-parity.json
```

`ASTRO_FLATTEN_BINARY` and `ASTRO_FLATTEN_TRACE_BINARY` may point to independently
built binaries. Missing data/binaries fail rather than skipping tests. Saved
`rustSourceSha256`, `testSourceSha256`, `traceSourceSha256`, binary hashes,
Cargo-lock hashes, `rustc`, and `environment` identify the executed evidence.

For native evidence, build **both** binaries with `--features native-accelerate`,
set `ASTRO_FLATTEN_BINARY` and `ASTRO_FLATTEN_TRACE_BINARY` to those binaries,
and pass `--backend native-accelerate --report <native-receipt.json>` to the same
test command. Keep portable and native receipts separate. The suite verifies
`response.provider.version` and the trace binary's `backend` field against
`--backend`; a mismatched build fails. `nativeSavgolAbi` records the component's
LP64 ABI in native receipts.
