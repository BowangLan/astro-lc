# Shared Rust centered day-fold parity

The independent suite establishes **scoped exact numerical parity** between
`astro_lightcurve::fold_input::prepare_folded_input` and Lightkurve 2.6.0
`LightCurve.fold(period=..., epoch_time=...)` with its default centered day phases.
It invokes the actual compiled PyO3 binding over the shared Rust kernel, then
batches the same cases through the production TypeScript `foldLightCurve` function.
The oracle is freshly executed installed Lightkurve, not our Python translation
or recorded phase arrays. No phase tolerance or output rounding is used.

The [receipt](evidence.json) records 202 passing comparisons:

- 36 full Kepler/K2/TESS SAP/PDC curves with/without supplied errors and three
  periods/epochs. All finite `TIME` rows are retained, without quality selection
  or cadence subsampling; native source measurements are promoted to float64.
- 120 seeded curves with irregular/unsorted timestamps, duplicates, gaps,
  negative/distant origins, periods from 0.0001 to 27 days, NaN/infinite flux and
  errors, and optional absent errors. Measurement columns are permuted, not
  recomputed or filtered by folding.
- 24 boundary grids at exact and adjacent-float half-period/cycle times across
  six periods and four origins, plus ten stable-tie/singleton/reversed-input cases.
- Nine explicit JD/BTJD/BKJD format controls and one actual omitted-default-epoch
  control on unsorted input, plus one empty curve with an explicit epoch.

For every comparison, Rust `actual.time`, `.originalTime`, `.flux`, supplied
`.fluxError`, and `.sourceIndices` equal the actual native corresponding arrays
exactly, including NaN/infinity positions. Production TypeScript matches the same
fresh oracle. Source identifiers are generated as `3 * input row + 7`, so tests
exercise aligned permutation rather than inferring identity from a flux value.
Equal compensated phases retain original input order, including large groups of ties.
A reversed pair of distinct two-part phases with identical float64 display values
is ordered by the retained day/fraction parts, matching native TimeDelta sorting.
When errors are absent, Rust deliberately preserves `actual.fluxError=None` and
TypeScript preserves `undefined`; Lightkurve's implicit error column is all NaN.
That adapter representation distinction is asserted explicitly.

The existing Rust phase arithmetic satisfied the original grid. The expanded
composition control additionally fixed sorting of distinct compensated phases
that collapse to the same float64 display value, in Rust and TypeScript. It
reproduces Astropy's two-part day subtraction, separate day/fraction seconds
products, NumPy negative-remainder convention, compensated seconds-to-days
conversion, and stable sorting. The validation change aligns TypeScript's invalid
column/time/overflow checks with Rust, instead of allowing nonfinite phase output.
Additional Rust/TypeScript unit controls reject period-seconds overflow, invalid
periods/epochs, nonfinite times, and misaligned scientific columns.

## Scope and validation

This covers finite float64 **same-scale linear day** inputs, positive finite
periods with finite seconds conversion, finite explicit epochs (or the caller's
first input timestamp), and default half-period centering. Timestamp magnitudes,
periods, and near-boundaries are represented in the saved cases, not an exhaustive
proof over every possible floating-point value. Matching NaNs compare numerically
rather than requiring identical NaN payload bits; no all-platform bitwise claim
is made.

Empty inputs with an explicit epoch return empty owned columns matching
Lightkurve. Lightkurve rejects an omitted-epoch empty input; TypeScript also
rejects it, while the Rust binding always requires an explicit epoch. That
rejection control is separate from successful array comparisons. Input validation
API identity is not claimed. UTC/leap-second conversions, physical time-unit conversion,
normalized phases, custom `epoch_phase`/`wrap_phase`, odd/even transit masks,
metadata replication, and cycle-number properties remain outside the existing
helper contract. There is still no standalone native benchmark provider operation
or browser WASM fold handler; algorithm parity is separate from registration.

## Reproduce

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation bin
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/fold-parity/test_fold_lightkurve_parity.py --download
# Later runs are offline; --report is optional.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/fold-parity/test_fold_lightkurve_parity.py --report .cache/astro-benchmark/fold-parity.json
cargo test --locked --manifest-path crates/astro-lightcurve/Cargo.toml
bun test apps/web/tests/fold-lightcurve.test.ts
```

The report's `sources[].url` and `.sha256` identify pinned official FITS products;
`selection` records the row policy. `cases[].inputSha256` hashes concatenated
prepared time/flux/error float64 bytes; absent errors add no bytes. The scalar
`cases[].period`, `.epoch`, `.timeFormat`, and `.defaultEpoch` specify folding
options. `cases[].fields` records exact column acceptance, and `.phaseSha256`
records the resulting phase bytes. `sourceHashes`, `bindingBinarySha256`,
`cargoLockSha256`, `rustc`, `testSourceSha256`, and `environment` bind the tested
source/binary/runtime identities. Missing data/bindings fail instead of skipping.
