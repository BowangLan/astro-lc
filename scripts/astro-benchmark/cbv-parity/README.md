# Native Rust CBV parity

This suite runs the real native Rust provider and fresh installed Lightkurve
2.6.0 CBVCorrector. It does not use recorded corrected arrays or our Python port.

From the repository root:

```sh
# Native seeded uncertainty parity requires the explicit matching macOS backend.
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml --features native-accelerate
# First use only: allow missing pinned observation/calibration downloads.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/cbv-parity/test_cbv_lightkurve_parity.py --download
# Subsequent verification is offline.
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/cbv-parity/test_cbv_lightkurve_parity.py --report .cache/astro-benchmark/cbv-parity.json
```

`--download` is opt-in. Ordinary runs are offline and missing
samples or native binaries fail. `--binary PATH` selects an independently built
provider, including an isolated target directory.

## Accepted numerical domain

Covered solver modes are `gaussian_prior`, `elasticnet`, and bounded optimized
`correct`. Inputs use sorted finite float64 times/flux, positive finite errors
or explicitly absent errors for unweighted/elastic-net fits, and aligned
one-based CBV columns. Nonnegative regularization, masks, clipping iterations,
PCHIP interpolation/extrapolation, external design matrices, and TESS CBV types
are tested. The real observation is the full selected 469-cadence Kepler Q0
KIC 4758604 curve and aligned eight-vector official CBV calibration. Synthetic
Kepler/K2/TESS contracts vary the other parameter/data branches. Synthetic
neighbors are explicitly distinguished from real downloaded targets.

`response.validationOutput.fields.flux` and `.fluxError` are checked at every
cadence under the declared `rtol=1e-11, atol=1e-10` numeric cap. The original
Kepler Gaussian-prior eight-vector `alpha=1e-4` case additionally requires exact
numeric equality; its benchmark policy is unchanged. The cap was declared
before measuring the expanded grid, not selected from residual maxima.
`cases[].normalEquationRoundoffEnvelope` separately records a conservative,
input-derived floating normal-equation forward-error envelope based on machine
epsilon, dimensions, normal-matrix condition, design-row norm, and input flux
scale. It is diagnostic and never relaxes the fixed acceptance cap. Optimizer
and coordinate-descent cases must meet that same cap; convergence tolerances do
not excuse a different selected model.

Seeded `propagate_errors=True` additionally requires `native-accelerate`, which
uses the public system NEWLAPACK ILP64 inverse/SVD backend matching the pinned
NumPy build. Rust performs correction, random stream generation, sampling,
model construction, and quantiles; there are no Python/Lightkurve calls in the
Rust algorithm. The default portable Cholesky uncertainty route remains a
separate implementation and **does not have seeded Lightkurve error-array
parity**. This suite intentionally fails those propagated-array comparisons if
run against that backend; it does not silently skip them. Native equality does
not establish browser/WASM or other-platform seeded equality.

## Optimized correction and resident neighbors

Lightkurve's default optimized correction normally searches/downloads nearby
curves to evaluate under-fitting. Network acquisition is outside this project's
scientific execution boundary. Rust now requires `options.neighbor_flux` when
`options.target_under_score > 0` (including its upstream default `0.5`). Each
outer array is one already preprocessed neighbor, with inner cadences aligned to
the full input curve. NaNs use JSON `null`. The kernel selects the same retained
and fit-mask cadences before calculating the real RMS-normalized correlation
metric. Missing neighbors fail clearly rather than substituting a perfect score.
To disable this metric, pass `target_under_score=0` explicitly.

The oracle substitutes only Lightkurve's acquisition helper with those resident
neighbor arrays. Its original correlation metric, over-fitting periodograms,
regularized fitting, and SciPy optimizer execute unchanged. Over-fitting uses
the shared actual Rust fast Lomb–Scargle kernel on explicit frequencies, not a
second approximate spectrum. RNG draws follow NumPy RandomState MT19937 and the
legacy Gaussian cache, including draws when no power increases.

## Corrected semantic differences

- ElasticNet's zero-L1/OLS path now respects scikit-learn's coordinate descent
  `tol` and `max_iter`; it no longer substitutes a normal-equation solve. The
  OLS, ridge, and elastic-net stopping criteria, including initial zero-model
  convergence, follow pinned scikit-learn 1.9.1.
- In the pinned Astropy build, Lightkurve's `Quantity(masked_array(model))`
  drops the fit mask before clipping residuals. The executed oracle therefore
  clips all finite residuals while fitting only selected rows. Rust now matches
  this behavior; the active-clipping regression previously differed by more
  than two flux units. This is a version-specific compatibility boundary.
- Unit weights used internally when errors are absent no longer appear as
  fabricated observed uncertainties in the returned error column. Partly
  nonfinite observed errors reject like RegressionCorrector.
- Optimized under-fitting no longer substitutes a hardcoded score of one.
- Solver-specific unknown options reject instead of being silently ignored.

Not claimed: automatic archive/neighbor acquisition; full diagnostic/coefficient
metadata absent from the provider result; negative-alpha compatibility; invalid
all-NaN Gaussian fits when no error prior can be defined; arbitrary ill-conditioned
regressions; or seeded portable/WASM uncertainty parity.

## Evidence

`evidence.json` saves per-case options, source/input hashes, raw source URLs and
SHA-256 identities, real FITS row selection, reference/runtime versions, actual
provider identity, source/compiler identities, maximum array differences, the
strict original case, and explicit rejections. `cases[].referenceAlpha` records
the selected upstream alpha, while Rust acceptance compares the resulting
scientific arrays. Synthetic neighbor inputs remain in `cases[].options` so the
correlation metric is reproducible. No reference output is a production input.

## Optimizer numerical regression

An additional synthetic case (`seed=19`, 256 cadences, over-fit optimization)
originally exposed a numerical selection failure: a few objective ULPs caused
stochastic Brent to take different branches. This was not accepted as parity,
even though the fixed Rust fit at its own alpha matched native exactly.

Aligning the shared Lomb–Scargle kernel's actual upstream weighted mean,
coordinate normalization, and absolute-time moment rephasing resolved this
regression. The saved control now checks the real provider, a production-source
observer, and fresh Lightkurve. It retains both complete objective traces,
selected alphas, the strict array comparison, an input-derived centered
resolvent range bound, common-seed objective comparisons, and an independent cap
at 0.1% of supplied measurement error. It never relaxes strict array acceptance.

`optimizerSensitivityControls[].acceptedArrayParity` and `.withinScientificCap`
expose this gate; `parityComplete` is true only for a full executed suite with
accepted controls. A normal CLI run exits nonzero if a future kernel change
reintroduces an unaccepted selection; `--allow-known-counterexamples` permits an
explicit diagnostic receipt without upgrading its stored status. Filtered test
runs produce `status="partial-coverage"`, not a full-parity claim.
