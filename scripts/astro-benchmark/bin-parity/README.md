# Shared Rust equal-duration bin parity

The independent suite supports **scoped algorithm parity** between
`astro-lightcurve/0.2.0` and Lightkurve 2.6.0 / Astropy 8.0.3 for equal-duration
binning of sorted finite float64 linear-day timestamps with a nonzero time span.
It invokes the compiled PyO3 binding over the same Rust kernel used by the native
provider and browser WASM; it never falls back to the Python translation.

The [saved receipt](../results/bin-algorithm-parity.json) records 180 independent
comparisons: 36 complete Kepler/K2/TESS SAP/PDC cases with/without errors,
60 seeded irregular/gapped/duplicate-time curves, 30 exact/fractional boundary
cases across three origins, 45 dense/adjacent-float boundary cases, and nine
NaN/infinity/error/scatter cases. Three additional upstream-rejection controls
are robust-extension tests and are not counted as parity comparisons.

Each comparison calls installed `LightCurve.bin()` afresh. `actual.time` is
compared exactly to `reference.time.value`. `actual.flux` and `.fluxError` use
`rtol=2e-13, atol=1e-12`, preserving matching NaN/infinity behavior. These small
bounds accommodate sequential versus NumPy reductions, not grouping differences.
`actual.counts`, `.memberOffsets`, and `.memberSourceIndices` are compared exactly
against a separate Astropy `aggregate_downsample()` call whose reducer collects
the actual source groups. `actual.binStart` and `.binSize` are exact request values.
No averaged source-index column is used to infer membership.

## Behavior fixed

The previous Rust/TypeScript/Python-reference implementation used uniformly
right-closed bins and rounded absolute timestamps. For `time=[0,1,2]`,
`flux=[1,3,5]`, and one-day bins, it returned `flux=[2,5]` instead of Lightkurve's
`[1,4]`. Changing only `<=` to `<` is insufficient: translated fractional input
timestamps can differ from the exact relative boundaries.

The current implementation reproduces Astropy's compensated two-part day
construction, cumulative bin starts, individually reconstructed ends, relative
seconds comparisons, and **global** start-precedence condition. Tiny reconstructed
overlaps disable start precedence for the grid, as in the pinned upstream code;
this is explicitly covered by dense and adjacent-float controls. Cadences outside
the reconstructed grid or in gaps are omitted together with their source IDs.
NaNs are excluded from reductions while infinities propagate. Finite supplied
errors select the global RMS branch; when none are finite, population flux
scatter is used. The scientific change is versioned by kernel `0.2.0` and
TypeScript adapter contract `2`; the WASM adapter rejects stale kernel identity.

## Standalone fold→bin adapter state

The standalone Rust provider prepares folding outside timing, retaining the
`FoldedBinInput` in `BenchmarkDataset.prepared_folded_bin`. Its private
`FoldedBinInput.time_parts` preserves the native two-part TimeDelta phase; the
wire-decoded `BenchmarkDataset.time` and other raw columns remain unchanged.
Timed `ops::bin::run()` borrows that resident fold through `bin_folded_input()`;
it neither folds again nor converts a collapsed array back into artificial parts.
The wrapper validates aligned finite parts and columns before binning. The
ordinary public `bin_light_curve()` float64-input contract remains unchanged.

The separate [provider receipt](provider-evidence.json) records nine actual
standalone-process comparisons: full Pi Mensae at three bin sizes, plus both
orders of a two-row input whose exported phases are equal but whose native low
parts differ, each at three bin sizes. Very narrow bins distinguish those native
parts; collapsing phases incorrectly produces one bin. The test requires exact
`validationOutput.fields.time`, `.counts`, `.memberOffsets`,
`.memberSourceIndices`, `.binStart`, and `.binSize`; flux/error reductions retain
the raw-bin suite's documented tolerance. Its oracle folds and bins installed
Lightkurve directly without replacing the native TimeDelta with `.value`.

## Limits and deliberate robust extensions

The pinned Astropy implementation raises on a singleton/zero-span curve and on
some repeated exact interior-boundary timestamps (for example `[0,1,1,2]`). Our
kernel deliberately handles empty/zero-span curves and assigns all repeated
interior-start timestamps consistently, preserving stable source lineage. Tests
assert both the upstream rejection and the deterministic Rust extension; those
cases do not establish parity with a successful reference output.

The domain excludes irregular/custom bins, custom aggregators, explicit external
start/end grids, unsorted/nonfinite timestamps, masked-array APIs, source float32
reduction semantics, UTC/leap-second transformations, and input-validation API
identity. Allocation is limited to 100,000 bins. Report `environment` identifies
the tested ARM64 runtime; another Astropy/compiler build needs a fresh run.
Finite input values whose elapsed seconds, bin width in seconds, reconstructed
boundaries, or midpoints overflow are rejected. Rust, TypeScript, and the Python
reference have regression controls for these failures; they are validation
extensions, not additional successful upstream parity comparisons.
WASM unit tests independently assert simple fractional and dense-overlap oracle
values, but actual Studio/browser integration is a separate verification gate.

## Reproduce

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation bin
bun run parity:rust:bin --download  # only when pinned FITS files are missing
bun run parity:rust:bin
bun run parity:rust:bin --report .cache/astro-benchmark/bin-parity.json
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/bin-parity/test_bin_provider_lightkurve_parity.py
bun run benchmark:astro:bin:test
bun test apps/web/tests/bin-lightcurve.test.ts
bun run test:wasm
```

Report `sources[].url` / `.sha256` identify verified official FITS products;
`selection` records the full-row extraction policy. `cases[].inputSha256` hashes
concatenated prepared float64 time/flux/error bytes (an empty error vector denotes
absent errors). `rustSources`, `bindingBinarySha256`, and `testSourceSha256` bind
source dependencies and the tested compiled binding. `cases[].fields` records
per-column acceptance and maximum absolute numerical differences; nonfinite
agreement is enforced by the assertions before a receipt can be emitted.

The provider receipt's `sourceSha256` binds the adapter, prepared dataset type,
shared fold/bin kernels, and test. `providerBinarySha256` identifies the executed
standalone binary. Its `cases[].fields` describes actual serialized validation
columns, separately from the raw-bin binding receipt above.
