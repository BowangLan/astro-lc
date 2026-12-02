# Native Rust PLD algorithm parity

The native Accelerate backend has scoped PLD algorithm parity with fresh
Lightkurve 2.6.0 on the declared cases below. This is **native backend-specific
numerical parity**, not all-platform bitwise equality or a WASM/browser claim.
The portable default still has two disclosed seeded-uncertainty mismatches.

## Independent coverage

`test_pld_lightkurve_parity.py` runs the actual standalone Rust provider and
independently constructs/corrects a real Lightkurve TPF for each case. It never
uses our Python translation or saved corrected-output arrays as its oracle.
The pinned Kepler Q0, K2 campaign 6, and TESS sector 2 products come from the
[pinned product catalog](../../lightkurve-parity/products.json).
Cached files are SHA-256 verified, and `--download` explicitly permits missing
pinned products to be downloaded.

The suite covers 69 real-data configurations: 66 accepted outputs and three
empty-background configurations rejected by both implementations. Four additional
contract checks reject unknown options, invalid RNG seeds, and nonboolean flags.
Accepted cases include:

- Complete eligible curves: 473 Kepler, 3,818 K2, and 18,699 TESS cadences, with
  bounded spline settings; additional 128/192/256/473/512-cadence selections.
- PLD orders 1–3, PCA components 1/3/4 and mission defaults, dense/sparse fits,
  multiple seeds, spline degrees/knots, trend restoration, background selection
  and normalization, pipeline source/PLD masks, and explicit fit cadence masks.
- Active iterative clipping, including controlled outlier injection into real
  `FLUX` rows 50 and 100. The three injected cases reject 74/152/119 cadences in
  the fresh native reference; this is not merely a no-op clipping test.
- Nine propagated-error cases spanning all three missions, seeds 0/7/42,
  dense/sparse fits, and PCA/order variants.

The saved [native receipt](evidence-native-accelerate.json) has `passed=true`.
Every accepted `cases[].fields.fluxError.status` is `"exact"`, including all
nine seeded propagation cases. `cases[].fields.flux.status` is `"exact"` in 59
cases and `"within-roundoff"` in seven. The largest observed absolute flux
roundoff difference is about `3.62e-7` electrons/second; the allowed differences
are computed without consulting observed discrepancies.

## Acceptance policy

The two historical benchmark cases, Kepler defaults and K2 order 1 / PCA 4,
retain zero tolerance. No benchmark catalog or tolerance was changed.
Matching nonfinite values and aligned array lengths are mandatory everywhere.

For newly covered solver/PCA shapes, the suite computes a conservative
normal-equation rounding envelope from the independently fitted reference model:
`8 * gamma_(2*n+8*k) * cond_inf(A) * (abs(X) @ abs(w) + abs(raw_flux))`,
where `gamma_m = m*eps/(1-m*eps)`, `n` is the final reference fit count, `k` is the
regressor count, and `A` is the regularized normal matrix. This is additionally
capped at **one millionth of each input measurement's formal uncertainty**.
This conditioning-aware envelope is an acceptance budget, not a proof covering
arbitrarily ill-conditioned designs or every possible PCA perturbation. The
independent scientific cap prevents an ill-conditioned solve from receiving an
unbounded allowance. It is not a relative percentage of source flux.

The propagated-error budget is `8*(k+8)*eps*(abs(X)@abs(w))`, reflecting dot-product
and quantile arithmetic on flux-scale Monte Carlo samples before subtraction.
It is not a percentage tolerance on stochastic error arrays: the earlier wrong
RNG/SVD sampler fails this check by many orders of magnitude. All nine native
seeded controls actually match exactly under the present reference build.
`cases[].fields.<field>.maxAbsoluteDifference` and `.maxAllowedDifference` retain
observations and budgets separately.

## Corrected uncertainty semantics

The previous implementation used a separate Mulberry32 stream, a Cholesky
transform, and a reset seed. Lightkurve continues the NumPy RandomState stream
after randomized PCA and uses SVD-based multivariate Gaussian draws. Rust now:

1. Shares the actual MT19937 state between randomized PCA and uncertainty draws.
2. Uses NumPy's cached legacy polar Gaussian transform, including the pinned
   ARM64 build's contracted radius arithmetic. This is a declared reference
   contraction policy, not a promise of universal NumPy-build bitwise behavior.
3. Uses an explicit optional native backend for `DGESV` inverse, `DGESDD` SVD,
   and BLAS vector multiplication, matching the reference's system Accelerate
   NEWLAPACK ILP64 ABI. Full covariance SVD covers the K2 default's larger
   coefficient space; no Python or Lightkurve is called by Rust at runtime.
4. Uses NumPy's quantile interpolation and median arithmetic on the 100 draws.

The reusable `astro-numerics` APIs are
`numpy_random::NumpyMt19937::{new,next_f64,next_normal}` and, under the
`native-accelerate` feature,
`native_accelerate::{inverse,square_svd,thin_svd,orthogonal_q,MultivariateNormal}`.
`MultivariateNormal::sample(&mut rng)` preserves the caller's ongoing state.
The native wrappers validate dimensions, aligned lengths, finite inputs,
workspace queries, and LAPACK status. Primitive tests check actual ILP64 calls,
orientation, singular failures, NumPy golden Gaussian draws, and cached Gaussian
state after uniform PCA draws. The optional QR/SVD helpers also cover shapes
outside the portable reference-arithmetic implementation's domain.

The feature links the public **system** Accelerate framework; there are no
machine-specific `.venv` library paths or Python dependencies in the Rust runtime.
Unsupported target platforms fail compilation explicitly when that backend is
selected. The default build remains portable and does not link Accelerate.
The std-only `astro-lightcurve` crate has no native LAPACK dependency.

## Explicit remaining portable limitation

The [portable receipt](evidence-portable.json) intentionally records
`passed=false`: K2's default and sparse seeded propagation cases still differ in
`fluxError` because the portable SVD's reference-identical leaf domain ends at
25 dimensions and its larger Jacobi fallback does not reproduce the reference's
seeded divide-and-conquer SVD basis. The same covariance distribution is not the
same seeded sample. Those cases remain in the suite and cause a nonzero exit;
they are not skipped or accepted under a statistical tolerance.

The remaining scoped exclusions are the full Lightkurve diagnostics/design-matrix
API, deprecated GP settings, arbitrary source dtype/storage combinations,
unbounded parameter interactions, frontend output padding/input precision,
worker transport, and WASM integration. A deterministic default seed of 42 is
an adapter policy; the fresh reference explicitly sets the same seed. Unknown
Rust options now reject rather than silently using defaults.

## Reproduce

From the repository root:

```sh
# Explicit native backend, keeping portable artifacts separate.
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --features native-accelerate --target-dir .cache/astro-benchmark/pld-parity/native-target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/pld-parity/test_pld_lightkurve_parity.py --backend native-accelerate --binary .cache/astro-benchmark/pld-parity/native-target/release/astro-benchmark-rust --download --report .cache/astro-benchmark/pld-parity/native.json

# Portable audit includes the disclosed seeded failures; expect nonzero exit.
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --target-dir .cache/astro-benchmark/pld-parity/target
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/pld-parity/test_pld_lightkurve_parity.py --backend portable --binary .cache/astro-benchmark/pld-parity/target/release/astro-benchmark-rust --report .cache/astro-benchmark/pld-parity/portable.json

cargo test --locked --manifest-path crates/astro-numerics/Cargo.toml --features native-accelerate
cargo test --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --features native-accelerate
```

Remove `--download` for subsequent offline runs. Reports record backend/platform,
linked library versions, compiler, source/input hashes, source rows' identity,
selection policy, options, field comparisons, budgets, and rejection/mismatch
outcomes. Input cubes and selected FITS remain ignored under `.cache/`.
