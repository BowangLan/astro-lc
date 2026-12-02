# Native Rust known-period transit workflow parity

The independent [suite](test_transit_lightkurve_parity.py) establishes **scoped
numerical composition parity** with fresh Lightkurve 2.6.0 / Astropy 8.0.3 for
`workflow.transit`: default `flatten(window_length=...)`, inclusive time exclusions,
median-centered symmetric clipping with five iterations, centered day folding at
a supplied period/epoch, and equal-duration binning. It executes the actual
standalone Rust benchmark provider, including its timed composition and fresh
untimed validation invocation. It does not use the Python translation or saved
expected arrays as an oracle.

The [saved evidence](evidence.json) records **112 successful comparisons**:

- 36 full Kepler/K2/TESS SAP/PDC comparisons at windows 31, 101, and 1001, each
  with supplied errors and absent errors. All finite `TIME` rows are retained,
  sorted stably, without subsampling or a quality mask.
- The complete source-bound Pi Mensae tutorial fixture, preserving the existing
  `PI_MENSAE_OPTIONS` and `PI_MENSAE_VALIDATION` definitions. Its
  `dataset.provenance.qualityPolicy.rejectBitmask=17087` and finite PDC flux
  selection use `prepare_pi_mensae_dataset()`. `dataset.sourceIndices` addresses
  finite-time observation rows, as in Studio.
- 60 seeded irregular/gapped curves across windows 31/101/301/1001, periods
  0.0713–27 days, four time origins, distant epochs, multiple overlapping and
  exact-edge exclusions, NaN flux/errors, absent/all-NaN errors, and shuffled
  source IDs. Every case has active finite-flux rejection; saved
  `cases[].removedAfterFirstClipIteration` demonstrates iterative rejection.
- 12 duplicate-time and fractional-bin cases plus three large stable phase-tie
  controls. Repeated input timestamps in these cases have equal measurements;
  arbitrary unequal duplicate-time trend anchors remain outside this scope.

Every comparison checks all **27** `response.validationOutput.fields` entries.
`flattened`, `masked`, `clipped`, and `folded` each expose `.time`, `.flux`,
`.fluxError`, and `.sourceIndices`; the remaining fields are
`folded.originalTime`, `period`, `epoch`, and `binned.time`, `.flux`, `.fluxError`,
`.counts`, `.memberOffsets`, `.memberSourceIndices`, `.binStart`, and `.binSize`.
Time arrays, original times, period/epoch, bin settings, and source membership
must match exactly. NaN/infinity positions must match. Source IDs independently
reconstruct the corresponding input times for each stage. Binned membership is
collected by an actual Astropy `aggregate_downsample()` reducer; averaged source
indices are never used as identity. Native reconstructed grid gaps can omit
cadences, so conservation across all folded rows is deliberately not asserted.

## Corrected composition boundary

Lightkurve folding retains Astropy `TimeDelta.jd1` / `.jd2` internally. Exporting
`TimeDelta.value` to float64 days collapses low bits. Previously, Rust composed
folding and binning through those collapsed day values, producing different bin
midpoints even when public folded phases matched exactly. For a five-point
control with period 2.713, epoch 1.1, and bin size 0.1, the second native midpoint
is `-0.95`; reconstruction from exported days produced `-0.9500000000000001`.

`FoldedBinInput.time_parts` now preserves the compensated day pairs internally,
and the native transit helper passes them to an internal binning route. Stable
phase ordering uses the retained pair. The route validates finite, aligned,
ordered parts. The existing public standalone float64 bin input contract is
unchanged. This is an internal native composition boundary; the browser/worker
contract does not export the extra parts, and these tests do not establish
bitwise native composition parity for a browser workflow crossing that boundary.

## Numerical bound and exclusions

The original strict flatten budget remains `rtol=1e-11, atol=1e-12`; benchmark
tolerances and historical `PI_MENSAE_VALIDATION` are unchanged. Only window1001
receives the constituent flatten suite's independently derived coefficient
operator allowance: the L1 distance between actual SciPy Savitzky–Golay
coefficients and an 80-digit exact projection, multiplied by maximum input
amplitude and the live interpolation absolute-weight sum. These cases additionally
execute the production flatten trace observer, requiring exact per-iteration
rows, segment cuts, and anchors against the actual native method, and exact
observer/public flattened output agreement.

The trend allowance propagates through division by the difference-of-reciprocals
identity with denominator lower bound `abs(nativeTrend)-trendBound`. Exact source
IDs carry the allowance through masking/clipping/folding. Native bin membership
determines the mean-flux allowance; RMS errors and centered population scatter
use the Euclidean bound divided by the square root of finite membership.
`cases[].fields.<field>.strictBudgetExceededCount` retains strict-budget
exceedances explicitly, while `.maxScaledDifference` checks the analytic bound.
No numerical allowance applies to selection, phase ordering, or membership.

Seventeen separate robust-extension/validation controls are saved under
`robustExtensionsAndValidation`, outside the 112 successful parity comparisons.
They assert native rejection for empty/all-excluded/all-clipped composition,
singleton output after exclusions, and seven known
repeated interior-bin-boundary shape errors, alongside deterministic owned Rust
outputs; invalid options and all-NaN flatten inputs are rejected by Rust.
Input-validation API identity is not claimed.

This is a sampled contract, not an exhaustive proof over all floating-point
clipping thresholds. Unknown-period recovery/search, arbitrary additional flatten
options, singleton/zero-span native binning, infinite flux/nonfinite time,
zero/nonfinite trends, time-scale conversions, metadata replication, and native
float32 intermediate arithmetic remain excluded. Exact represented FITS float32
values are promoted to float64 before both computations. Constituent
[flatten](../flatten-parity/README.md), [clipping](../outliers-parity/README.md),
[folding](../fold-parity/README.md), and [binning](../bin-parity/README.md) suites
document their separate domains. Browser/chart correctness is a separate gate.

## Reproduce

From the repository root:

```sh
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --target-dir .cache/transit-parity-target
cargo build --release --locked --manifest-path scripts/astro-benchmark/flatten-parity/trace-provider/Cargo.toml --target-dir .cache/flatten-parity-trace-target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/transit-parity/test_transit_lightkurve_parity.py --binary .cache/transit-parity-target/release/astro-benchmark-rust --download
# Subsequent executions are offline; --report is optional.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/transit-parity/test_transit_lightkurve_parity.py --binary .cache/transit-parity-target/release/astro-benchmark-rust --report .cache/astro-benchmark/transit-parity.json
cargo test --locked --manifest-path crates/astro-lightcurve/Cargo.toml
```

Without `--binary`, `ASTRO_TRANSIT_BINARY` or `target/release/astro-benchmark-rust`
is used. `ASTRO_FLATTEN_TRACE_BINARY` can select a separately compiled observer.
Missing binaries/data fail instead of skipping. `sources[].url` / `.sha256`
identify verified pinned FITS inputs. `cases[].inputSha256` hashes canonical JSON
for the prepared `dataset.time`, `.flux`, optional `.fluxError`, and
`.sourceIndices` vectors; `cases[].options` records every composition option.
`sourceHashes`, `rustBinarySha256`, `traceBinarySha256`, lock hashes, `rustc`, and
`environment` bind the receipt to executed sources, binaries, and runtime.
