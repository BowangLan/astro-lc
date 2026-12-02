# Native Rust BLS parity

The [fresh differential suite](test_bls_lightkurve_parity.py) executes the
installed pinned Lightkurve 2.6.0 / Astropy 8.0.3 oracle. The
[saved receipt](../results/bls-algorithm-parity.json) records 146 accepted cases:
133 exact core comparisons and 13 explicit flatten→BLS comparisons, plus 36
invalid/unsupported/no-fit rejections. No reference recordings or Python BLS
reimplementation supply the scientific results.

For `options.flatten=false`, every `validationOutput.fields.period` and `.power`
value must equal the fresh native output exactly. Every finite-power fit also
requires exact `.duration` and `.transitTime`. Astropy allocates uninitialized
metadata for no-fit (`power=-Infinity`) trials: `cases[].undefinedReferenceMetadataTrials`
identifies those trials; the suite compares every period/power and asserts Rust's
explicit `.duration=0` and `.transitTime=dataset.time[0]` fallback. A separate
all-no-fit example proves native power is entirely `-Infinity` and Rust rejects
the search without inventing a positive peak. Historical benchmark exact policy
is unchanged.

The core cases cover full finite Kepler/K2/TESS SAP and PDC curves, weighted and
unweighted searches, seeded transits/noise/gaps/duplicate times, short curves,
float32 values promoted to float64, duration order/duplicates, all trial counts
2–17, phase-bin boundaries, and time origins including negative and large dates.
An aarch64 receipt exercises NEON, eight/four-trial batches, and scalar remainder
loops; it does not establish the separately compiled non-aarch64 implementation.

`options.minimumPeriod` and `.maximumPeriod` are optional Studio bounds, not
Astropy `autoperiod` defaults. The derived lower bound is
`max(4 * median(positive time gaps), max(options.durations) + cadence)`; the upper
bound is the observation span divided by three. The explicit inverse-frequency
grid uses a floored trial count. Each native call receives that exact public grid;
Rust generates its own grid inside the operation. Explicit null bounds, malformed
types, invalid ranges/durations/windows/factors, unsupported solver/grid/mask
options, and nonfinite/unsorted/mismatched inputs are rejected. Invalid or absent
`dataset.fluxError` entries select the documented all-or-none unweighted fallback;
zero errors are checked against native `flux_err=None`. Extremely tiny positive
`options.frequencyFactor` is rejected before integer conversion can overflow.

## Flatten integration and precision

For `options.flatten=true`, the oracle explicitly calls `LightCurve.flatten`
with the corresponding window, then `to_periodogram`. Tests compare Rust's
prepared `validationOutput.fields.flux` and `.fluxError` to the native flatten
arrays at `rtol=1e-11, atol=1e-12`, prove integrated Rust output equals a separate
Rust call on those prepared arrays, and compare the core to native BLS on those
identical arrays with exact acceptance. Windows 3/51/101/301/1001 and full mission
PDC curves are covered.

For the integrated native-flatten comparison, the saved
`cases[].flattenFluxMaxAbsDifference` is `delta=max(abs(y_rust-y_native))`, and
`cases[].weightRelativePerturbation` is
`epsilon=max(abs(w_rust/w_native-1))`. If
`Y=max(abs(y_native-median(y_native)))`, each candidate's weighted group mean
changes by at most `delta + 2*Y*epsilon/(1-epsilon)`. Thus its depth changes by
at most `D=2*delta + 4*Y*epsilon/(1-epsilon)`, and its likelihood changes by at most
`0.5*sum(w_native)*(epsilon*(2*Y+D)^2 + D*(4*Y+D))`.
Taking the maximum over candidates preserves that bound. The suite applies this
input-derived bound (`cases[].powerAnalyticalAbsoluteBound`) plus ordinary
`1e-11/1e-12` arithmetic allowance to every finite `.power` value; this is not a
tolerance inferred from the observed power discrepancy. All nonidentity-window
`.duration` and `.transitTime` winners remain exact.

**Portable counterexample:** with the default portable backend, window 3 with the default polynomial order 2 is
mathematically the identity filter. Its flattened light curve has no physical
residual signal; different Savitzky–Golay roundoff produces a tiny pseudo-signal.
The unweighted example changes `validationOutput.fields.transitTime[19]` from
native `0.25` to Rust `0.245` days. The suite requires that difference to remain
observable and records both values in `cases[].candidateDifferences.transitTime`;
`cases[].pipelineClassification="identity-filter-roundoff-counterexample"`
prevents an exact integrated-pipeline claim. Core BLS on identical prepared
arrays is still exact. No epoch tolerance hides the different candidate.

With `--features native-accelerate`, flatten uses a reusable DGELSD-based
Savitzky–Golay implementation that reproduces the pinned SciPy window-3 roundoff.
Both weighted and unweighted window-3 cases require bitwise-equal prepared
`validationOutput.fields.flux`/`.fluxError` and all four integrated BLS fields,
including every `.power` and `.transitTime` value. These cases record
`cases[].pipelineClassification = "native-identity-filter-exact"`; the native
unweighted example's `validationOutput.fields.transitTime[19]` equals native
`0.25` days. The default portable counterexample remains covered independently.

`response.provider.version` identifies the selected backend. The SG component
uses the public Accelerate NEWLAPACK **LP64** DGELSD ABI used by installed SciPy,
separately from the backend's NumPy ILP64 primitives; native receipts record
`nativeSavgolAbi = "apple-accelerate-newlapack-lp64"`. No Python or venv library
runs inside either provider. Source pins and retained BSD-3-Clause notices are
documented in [flatten parity](../flatten-parity/README.md). Other native windows
retain the analytical preprocessing budget and exact candidate acceptance.

Excluded: user-supplied explicit period grids, alternate objective/method or
oversampling, preprocessing masks/time exclusions/outlier options, arbitrary
filter settings beyond the existing BLS window option, native float32 filtering
arithmetic, and browser/WASM execution. These tests establish sampled native
contract evidence, not an exhaustive proof over all accepted floating-point data.

## Reproduce

```sh
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --target-dir .cache/bls-parity-target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/bls-parity/test_bls_lightkurve_parity.py --binary .cache/bls-parity-target/release/astro-benchmark-rust --report scripts/astro-benchmark/results/bls-algorithm-parity.json
```

The default binary is `target/release/astro-benchmark-rust`; `--binary` or
`ASTRO_BLS_BINARY` overrides it. `--download` explicitly acquires missing pinned
products through `prepare_data.acquire`; ordinary runs are offline and fail for
missing data/binaries. `sources[]` records raw URLs and checksums,
`cases[].inputSha256` identifies serialized inputs, `cases[].options` records
actual options, and the receipt saves source/binary/Cargo-lock hashes, compiler,
platform and installed dependency versions. Format sources before regenerating
this receipt.

To produce native evidence, add `--features native-accelerate` to the build and
`--backend native-accelerate` to the test, pointing `--binary` at that build.
Write a separate native receipt; `--backend portable` is the default and verifies
the portable provider version. A binary built for the other backend is rejected.
