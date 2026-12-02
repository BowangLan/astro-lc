# Native Rust Lomb–Scargle differential evidence

The [suite](test_lomb_scargle_lightkurve_parity.py) runs fresh pinned Lightkurve
2.6.0 / Astropy 8.0.3 calls against the actual standalone Rust operation. The
[portable receipt](evidence.json) and [native Accelerate receipt](evidence-native-accelerate.json)
each certify all 161 cases and contain 47 invalid/unsupported-input checks
(`parityComplete=true`). Both retain the complete exact-Nyquist regression at the
unchanged strict tolerance. These are sampled contracts, not an exhaustive proof
over every accepted input.

`validationOutput.fields.period` is exact. The historical 4096-row TESS / 1024-trial
case retains the existing `validationOutput.fields.power` acceptance of
`rtol=1e-12, atol=1e-13`; its oracle is freshly computed from the pinned FITS
selection, not a saved output. Every new core case saves
`cases[].strictLegacyPolicyPassed`, including each exceedance. New raw-flux,
large-offset, and nearly singular domains use the independently derived envelope
below, capped at 0.1% of the input flux RMS variability. This does not change the
benchmark policy.

Coverage includes every finite TIME/SAP and TIME/PDC row in each pinned
Kepler/K2/TESS curve, stable ascending time, without subsampling or quality masks;
small datasets and mixed FFT sizes; seeded signals/noise; duplicate timestamps;
gaps; negative/large time origins; flux scales/signs/offsets; float32 values
explicitly promoted to float64; and the optional Studio bounds. The lower default
is twice the median positive time gap; the upper default is the observation span
divided by three. `options.frequencyFactor` generates the explicit inverse-frequency
grid with a floored trial count. This is the Studio grid, not native autopower.
The oracle receives that grid in ascending frequency order and its amplitude
array is reversed to the public ascending-period order.

The contract uses equal weights: `dataset.fluxError` does not weight this LS
solver. Positive, zero, and nonfinite error values are tested; error-column length
still must match `dataset.time`. Alternate methods, normalizations, weights,
harmonics, masks, and public explicit-grid options are rejected. Malformed
bounds/booleans/windows/durations, nonfinite or unsorted inputs, and resource
limits are tested. The shared `amplitude_on_frequency_grid` API is independently
executed through a [transport-only wrapper](frequency_grid_wrapper.rs) importing
production Rust modules; 12 cases compare it directly with fresh native explicit
frequency calls. Zero/near-zero singular frequencies, irregular/tiny irregular
grids, invalid samples and excessive grids are rejected.

The Rust kernel now follows upstream normalized-weight centering, time/grid
multiplication order, wrapped fractional offsets, Chebyshev recurrence order,
separate phase rotations, and absolute-time rephasing. The optional
`native-accelerate` feature centers through public CBLAS DDOT, matching the pinned
NumPy backend. Its scatter follows the upstream complex-array order literally:
construct the low-rank U factors, weight centered flux before its phase, round
each complex product before ordered bincount accumulation, and reduce the 14
complex FFT columns using NumPy's four-lane pairwise order. The existing Rust
Stockham FFT is sufficient; no PocketFFT dependency or runtime Python calls are
used. The default build retains the optimized portable scatter and weighted
reduction for ordinary fits. If its computed rotated Gram variance ratio falls
below `sqrt(f64::EPSILON)` (condition number above roughly `6.7e7`, losing half
the mantissa), it falls back to the same literal pure-Rust scatter with a pairwise
normalized-weight mean. This trigger depends only on computed conditioning,
never input identity or observed oracle discrepancies. These ordering fixes also resolve the CBV seed-19 optimizer regression; see the
separate CBV receipt for that complete operation.

## Numerical envelope and explicit limitation

Let `a=pi/4`. The Bessel bound
`|J_m(a)| <= exp(a*a/4)*(a/2)^m/m!` bounds every coefficient in the rank-14
Chebyshev expansion (`|T_p|<=1`). The suite sums the omitted coefficient tail and
bounds the beyond-80 remainder geometrically. A standard
`gamma_k=k*u/(1-k*u)`, `u=2^-53`, covers sample scatter, the 14×14 coefficient
contraction, Chebyshev recurrences, and FFT butterfly operations. Neither an
observed Rust/native discrepancy nor a fitted maximum enters this calculation.
The resulting moment difference bound is `eta`; the two independently rounded
means have bound `mean_error=2*gamma_(n+2)*mean(abs(flux))`.

For normalized floating-mean sinusoid Gram matrix `G` and projection vector `b`,
the amplitude is `sqrt(2*b.T*inv(G)*b)`. Native LRA trigonometric moments supply
its eigenvalue lower bound `lambda`. With `E=8*eta` and
`e=sqrt(2)*(eta*mean(abs(centered_flux))+mean_error*(1+eta))`, the amplitude
perturbation is bounded by

```
sqrt(2)*e/sqrt(lambda-E)
  + native_amplitude*(1/sqrt(1-E/lambda)-1)
```

The suite requires `lambda>E` and every bound below `0.001*std(input_flux)`.
`cases[].roundoffBudget` records the coefficient tail, moment and mean bounds,
minimum Gram eigenvalue, maximum amplitude bound, and independent scientific cap.
These are sampled numerical certificates under ordinary floating-point error
assumptions, not an exhaustive theorem about every platform/libm implementation.

**Strict singular regression:** the perfectly uniform cadence/default-grid example
includes exact Nyquist and a Gram eigenvalue about `8.88e-16`; the perturbation
certificate cannot certify it. The conditioning fallback instead passes the same
complete 1263-trial spectrum at the original `1e-12/1e-13` policy. Its maximum
amplitude discrepancies are `2.53e-15` for portable Rust and `8.42e-16` for the
native backend. Both receipts save `cases[].parityCertified=true`,
`cases[].classification="exact-nyquist-strict-regression"`, and
`cases[].roundoffBudget.certificateStatus="strict-policy-pass"`. Both backend
runs hard-assert that strict policy; no perturbation allowance, changed guard,
removed input, or enlarged tolerance hides the singular case.

Eight flatten pipelines cover windows 3/51/101/301/1001 and all three full PDC
curves. Prepared `validationOutput.fields.flux` and `.fluxError` are checked at
`1e-11/1e-12`. Integrated output must exactly equal a separate Rust call on those
prepared arrays; the independent native core on those identical arrays retains
the historical tolerance. For separate native flattening, if
`delta=max(abs(flux_rust_flat-flux_native_flat))`, the projection/Gram norm gives
the input-derived amplitude allowance `2*delta/sqrt(minimum_eigenvalue)`.
`cases[].powerAnalyticalAbsoluteBound` saves that allowance. The identity window
3 may select a different roundoff peak, so no universal discrete-peak claim is
made for flat, tied, or numerically identity-filtered inputs.

## Reproduce

```sh
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --target-dir .cache/lomb-scargle-parity-target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/lomb-scargle-parity/test_lomb_scargle_lightkurve_parity.py --binary .cache/lomb-scargle-parity-target/release/astro-benchmark-rust --report scripts/astro-benchmark/lomb-scargle-parity/evidence.json
cargo build --release --locked --features native-accelerate --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --target-dir .cache/lomb-scargle-native-parity-target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/lomb-scargle-parity/test_lomb_scargle_lightkurve_parity.py --binary .cache/lomb-scargle-native-parity-target/release/astro-benchmark-rust --report scripts/astro-benchmark/lomb-scargle-parity/evidence-native-accelerate.json
```

The default binary is `target/release/astro-benchmark-rust`; `--binary` or
`ASTRO_LS_BINARY` overrides it. `--download` acquires only missing pinned products
through `prepare_data.acquire`, outside the measured operation. Ordinary runs are
offline and fail for missing products/binaries. The helper wrapper builds offline
under `.cache` using the same production modules and backend as the selected
binary. Receipts save source/binary/lock hashes, compiler, platform, dependency
versions, input hashes, options, and raw source checksums. Browser/WASM execution
and native float32 filtering arithmetic are outside this receipt.
