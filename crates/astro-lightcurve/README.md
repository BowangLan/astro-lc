# Shared native light-curve kernels

This std-only crate supplies `lightcurve.bin` to the standalone Rust benchmark
provider and the Python/PyO3 bin binding, including their known-period transit
workflow, and the browser WASM binning binding. TypeScript remains Studio's default;
see [shared scientific runtimes](../../docs/shared-scientific-runtimes.md) for selection.

`bin::bin_light_curve` accepts sorted finite day timestamps, aligned flux and
optional flux errors, uint32 source indices, and a positive day bin size. It
returns midpoint `time`, NaN-aware mean `flux`, RMS `flux_error`, `counts`,
`member_offsets`, `member_source_indices`, `bin_start`, and `bin_size`. When no
input error is finite, `flux_error` is population flux scatter. Empty bins retain
NaN flux/errors and zero counts; membership includes cadences with missing flux.
Cumulative bin starts and individually reconstructed ends use compensated
Astropy day arithmetic. Start precedence applies when no adjacent boundaries
overlap; tiny reconstructed overlaps retain Astropy's right-closed fallback.
Relative seconds preserve fractional-edge decisions. Cadences outside the final
reconstructed edge or in tiny gaps are omitted, matching the upstream grouping.
NaNs are excluded from reductions; infinities propagate as in NumPy.
Zero-span inputs and duplicate exact interior edges remain robust extensions
where pinned Astropy rejects; see the independent bin parity receipt. Allocation is
limited to 100,000 bins, matching the TypeScript contract.

`fold_input::prepare_folded_input` provides centered, compensated day arithmetic
and stable aligned sorting. Its `FoldedBinInput.original_time` retains timestamps
in the same order as folded phases and `source_indices`. Standalone binning calls
it during untimed setup; the transit workflow calls it inside timing. It is not a
new standalone fold provider. Its source headers link to the pinned upstream Astropy
files; attribution and license texts are retained beside this file.

`transit::complete_transit_workflow` accepts the provider's freshly flattened
`CurveColumns`, applies inclusive time exclusions, clips at a median-centered
population standard deviation for up to five iterations, using original-order
NumPy pairwise reductions and final direct clipping bounds. The std-only
`astro-numerics` dependency supplies those reductions with native features disabled.
It folds at the supplied
period/epoch, and bins. `TransitOutput` owns every stage, the sorted original
timestamps, and exact bin membership. The caller must execute the existing
flatten kernel and this composition in the same timed invocation. Input
decoding/preparation belongs outside timing; no stages are cached there.

From the repository root:

```sh
cargo test --locked --manifest-path crates/astro-lightcurve/Cargo.toml
```

See the parent [benchmark README](../../scripts/astro-benchmark/README.md#native-rust-and-python-ports) for
building the PyO3 extension, native binding tests, and independent Lightkurve
validation on the Pi Mensae case. Exact results established there apply to that
pinned input and reference build; other platforms need fresh validation.
