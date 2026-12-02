# Shared Rust sigma-clipping parity

The suite establishes **scoped exact output parity** with Lightkurve 2.6.0
`LightCurve.remove_outliers(sigma=..., maxiters=5, return_mask=True)` for the existing
symmetric positive finite sigma contract. Computation uses float64 flux,
median centering, population standard deviation, `axis=None`, and five iterations.
The pinned Astropy 8.0.3 environment uses NumPy 2.5.5 reductions without optional
Bottleneck. Other reduction backends require a fresh run, particularly at exact
clipping boundaries.

The [saved evidence](evidence.json) records **851 fresh comparisons**:

- 36 complete Kepler/K2/TESS SAP/PDC curves across sigma 1, 2, 3, 5, 6, and 10;
- 600 seeded comparisons at and one representable value below/above a native
  clipping threshold;
- 160 independently seeded noisy curves with large/small baselines, injected
  outliers, NaNs/infinities, and active iterative rejection;
- 55 short/constant/signed-zero/overflow/underflow and iterative controls.

Every case invokes the actual compiled PyO3 binding over
`crates/astro-lightcurve/src/transit.rs`, then fresh installed Lightkurve. The
suite checks `native.outlier_mask_core()` against the returned native rejection
mask with **zero tolerance**. It additionally invokes the actual Rust transit
selection helper and compares `output.clipped.time`, `.flux`, `.fluxError`, and
`.sourceIndices` exactly to the reference filtered curve. All successful cases
also execute production TypeScript `outlierMask()` through a batched Bun adapter
and require exactly the same masks. There are no reference recordings or calls
from the production Rust kernel to NumPy, Lightkurve, or Python.

## Behavior corrected

The old implementation sorted flux before computing spread, centered a sequential
mean around the median, and compared an absolute distance to a symmetric limit.
These are mathematically similar but make different floating-point decisions at
clipping boundaries. In the first threshold regression, Rust previously rejected
source rows 2 and 4 while Astropy retained every row.

The shared Rust kernel now preserves cadence order for spread, reuses the std-only
`astro-numerics::summation::pairwise_sum`, computes NumPy's ordinary mean and
squared deviations, and compares each flux directly with the lower/upper bounds.
It sorts only a copy for the median; the even-length median uses NumPy's addition
then division policy. The final mask follows Astropy's `axis=None` masked-output
rule by applying the last computed bounds to original flux, rather than returning
an accumulated union of earlier rejection bits. TypeScript and the explicitly
selected Python reference follow the same semantics. The shared light-curve
crate remains portable/std-only: its new numerical-crate dependency disables
default features, and clipping does not use optional native LAPACK.

## Limits and validation controls

This does not implement asymmetric thresholds, custom center/spread functions,
other iteration limits, axes, mask-growing, masked-array input APIs, alternative
columns, or native float32 reduction semantics. The APIs accept only the declared
sigma argument; other Lightkurve options are not advertised as supported.
FITS/source float32 values are promoted to float64 before both implementations.
Invalid sigma values are rejected by Rust; five validation checks do not count
as upstream API parity because Lightkurve has a wider parameter contract.

Pinned Lightkurve raises a scalar-mask `ValueError` for empty curves. Five
separate tests assert that rejection and our deterministic empty Rust/TypeScript
mask as a robust extension; they are **not** counted as successful parity cases.
Nonempty all-invalid flux, zero spread, and extreme finite arithmetic are tested
against successful upstream outputs, including its overflow behavior. A clipping
mask is not an assertion that rejected excursions are scientifically spurious.

Native tests do not establish worker/chart correctness. The parent integration
suite must rerun Studio/browser checks after the TypeScript clipping change.

## Reproduce

From the repository root:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation bin --python-only
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/outliers-parity/test_outliers_lightkurve_parity.py --download
# Later executions are offline; report generation is optional.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/outliers-parity/test_outliers_lightkurve_parity.py --report .cache/astro-benchmark/outliers-parity.json
cargo test --locked --manifest-path crates/astro-lightcurve/Cargo.toml
bun test apps/web/tests/remove-outliers.test.ts
```

Report `sources[].url` / `.sha256` identify verified FITS products and `selection`
describes row selection. `cases[].inputSha256` hashes prepared flux/time/error
float64 bytes; `.maskSha256` identifies the exact oracle rejection mask.
`.fields` records exact scientific-column acceptance. `rustSources`,
`testSourceSha256`, `typescriptProviderSha256`, and `bindingBinarySha256` identify
the executed code and numerical dependency. No nonfinite value is serialized as
zero: the Bun test transport uses explicit string tokens for NaN/infinities.
