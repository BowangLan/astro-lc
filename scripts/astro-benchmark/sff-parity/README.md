# Native Rust SFF parity

The [independent suite](test_sff_lightkurve_parity.py) compares the actual Rust
`correctors.sff` provider against fresh installed Lightkurve 2.6.0
`SFFCorrector.correct()` calls. It does not consume reference recordings or call
our Python translation as its oracle. Native seeded uncertainty equality requires
the explicitly selected `native-accelerate` feature; the portable default remains
available with the basis limitation described below.

## Evidence and scope

The [saved report](evidence.json) has 109 cases across nine unittest methods:
88 exact scientific-array comparisons, eight independent both-reject controls,
11 explicit Rust validation/unsupported-option controls, and two separately
identified robust extensions for an upstream centroid-missingness bug.

For every successful comparison, all values and NaN positions in Rust response
`validationOutput.fields.flux` and `.fluxError` agree with native
`reference.flux.value` and `.flux_err.value` at **zero numeric tolerance**.
No benchmark policy or tolerance was changed. Reference `source_index` values
independently align returned rows into the original input cadence grid; padding
is an explicit provider integration contract, rather than a claim that
Lightkurve's dropped-row output has the same shape.

Coverage includes:

- Official pinned Kepler Q0 KIC 4758604, K2 campaign 6 EPIC 212779596, and TESS
  sector 2 TIC 307210830 SAP/centroid measurements. Full eligible Kepler data
  appear in the regular cases; explicit K2/TESS full cases retain all eligible
  rows. Bounded cases select evenly spaced rows in stable ascending time order.
  Selection uses finite `TIME`, `SAP_FLUX`, positive `SAP_FLUX_ERR`, `MOM_CENTR1`,
  and `MOM_CENTR2`, with no quality-mask filtering. Full Kepler at timescale three
  days has too few spline knots and is explicitly a both-reject control.
- Windows 2/4/10/20; bins 1/3/5/7; degrees 0–5; timescales 1.5/3/5 days;
  iterations 1/2/3/5/7/8; sigma 2/3/5; restore-trend and dense/sparse branches;
  break indices; centroid overrides; additional design vectors; fit masks;
  and deprecated `polyorder`'s native no-op behavior.
- Eighteen independently generated irregular synthetic curves with noise,
  centroid arcs, gaps and outliers, with combinations of the above parameters.
- Float32, float64, mixed flux/error storage, unitful/unitless flux, missing/all-NaN
  errors, and both seed 42 and 123 for propagated errors. Dense and sparse
  seeded uncertainty outputs are checked on all three missions.
- A fully masked fit, which must use its finite Gaussian priors rather than
  fail automatically; and combined fit-mask/strong-outlier clipping at sigma 2,
  eight iterations. The latter follows actual pinned Astropy behavior: converting
  the masked regression model to a Quantity drops the residual mask, so excluded
  fit samples still contribute to sigma-clipping statistics.

These finite grids support scoped algorithm parity, not an exhaustive proof over
every accepted number or every Lightkurve API property. The operation's native
benchmark contract returns flux/error arrays, not the complete corrector's
arclength, coefficient, diagnostic, or plotting objects. Browser/WASM execution
and worker lineage are separate integration gates.

## Corrections established by this work

Rust now rejects partially missing errors and nonfinite input time/flux like
`RegressionCorrector`. Absent or all-NaN errors remain NaN in the final corrected
error array even when model-error propagation is enabled; they do not become
finite observation errors. Unknown options and invalid random seeds are rejected
explicitly instead of ignored. With no fit cadences, finite priors may still
constrain a valid regression; an unregularized singular system is left to the
ordinary solver's error path.

The old independently seeded Mulberry32/Cholesky uncertainty path was replaced.
Both native and portable paths use the shared NumPy-compatible MT19937/legacy
Gaussian stream, continuously across all 100 model draws. The sample median and
16th/84th percentiles follow NumPy's arithmetic. SFF performs no earlier PCA RNG
consumption, so the seeded stream starts at the requested seed.

With `native-accelerate`, covariance inversion and the SVD transform use the
reusable system Accelerate NEWLAPACK ILP64 backend also used by the pinned NumPy
build. Rust still executes SFF, constructs the precision/design matrices, samples
coefficients and forms model errors; there is no runtime Python/Lightkurve call.
The provider's version includes `apple-accelerate-newlapack-ilp64`, and the report
records that actual version plus source/binary/runtime identities. This is a
native macOS capability, not a claim about a portable/WASM LAPACK implementation.

The portable covariance path uses LU inversion and a symmetric Jacobi SVD/eigen
factor, ordered by singular magnitude. Its draw distribution matches the
covariance definition and its RNG stream matches NumPy, but singular-vector
signs/basis may differ from native DGESDD. **Portable seeded propagated-error
arrays are not claimed to match native NumPy.** The suite intentionally does not
silently skip propagated-error cases when passed a portable binary. A portable
unit test independently checks covariance reconstruction at three scales,
including scales below the old absolute eigen-convergence threshold.

## Explicit upstream bug and robust extension

When default centroid columns contain NaNs on different rows, the pinned SFF
method removes each centroid column separately and then creates unequal arrays,
raising a ragged-shape `ValueError`. Rust retains its joint finite-centroid
selection and original-grid padding. The two cases are saved under
`cases[].status = "upstream-bug-robust-extension"`, not counted as unmodified API
parity. Their numerical output is independently checked by the exact native SFF
method after only jointly selecting the working corrector's finite centroid rows;
its original raw light curve and normalization/rescaling inputs remain intact.

Source `random_seed` is a provider-specific reproducibility option rather than a
Lightkurve method keyword. Tests seed NumPy explicitly before the native call;
no equivalence is claimed for an unspecified external NumPy RNG state.

## Reproduce

From the repository root, on macOS with the pinned scientific environment:

```sh
cargo build --release --locked --features native-accelerate --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/sff-parity/test_sff_lightkurve_parity.py --download
# Subsequent runs are offline. Save fresh reports separately from this receipt.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/sff-parity/test_sff_lightkurve_parity.py --report .cache/astro-benchmark/sff-parity.json
cargo test --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml ops::sff
```

`--binary PATH` selects an isolated build. Missing data/binaries fail rather than
skip. `sources[].url` and `.sha256` identify FITS inputs; `selection` specifies the
row policy. Successful `cases[].inputSha256` hashes the full canonical prepared
input descriptors, including source indices. `cases[].options` records parameters,
`cases[].fields.<field>` records exact results, and `cases[].providerVersion`
identifies the executed backend. `rustSourceSha256`, `sharedSources`,
`testSourceSha256`, `rustBinarySha256`, `workspaceCargoLockSha256`, `rustc`, and
`environment` identify reproducible code and numerical dependencies.
