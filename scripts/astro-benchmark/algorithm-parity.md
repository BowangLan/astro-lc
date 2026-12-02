# Rust algorithm parity: evidence and limits

See the [core operation index](../../docs/lightkurve-operations-index.md) for the
full implementation and parity backlog across TypeScript, native Rust, and WASM.

The historical timing suite establishes agreement for its selected inputs and
settings. It is not sufficient evidence of algorithm parity across an operation's
supported input space. In particular, exact output on a single recorded workload
can miss boundary rules, alternate error handling, and parameter branches.

## BLS: exact core and explicit preprocessing boundary

The [independent BLS suite](bls-parity/README.md) now records 133 exact core
comparisons, 13 flatten-integration controls, and 36 rejected/unsupported/no-fit
requests in the [saved receipt](results/bls-algorithm-parity.json). It executes
fresh pinned Lightkurve against the actual standalone Rust provider, covering
full multi-mission SAP/PDC curves, synthetic signals/noise, weighting, defaults,
multiple duration/grid sizes, SIMD/remainder paths, and validation boundaries.
Every trial's `validationOutput.fields.period` and `.power` is exact on identical
prepared inputs, as are `.duration` and `.transitTime` wherever the reference fit
is defined. No-fit metadata allocated by Astropy without initialization is
explicitly identified rather than treated as an oracle.

Scope remains fast likelihood BLS, oversample ten, finite sorted float64 inputs,
explicit inverse-frequency grids, and the documented all-or-none weighting
policy. Studio-derived default period bounds are not Astropy's automatic-grid
defaults. Unsupported methods/oversampling/masks/options now reject explicitly;
extremely small frequency factors cannot overflow the trial-count conversion.
Historical benchmark exact policies remain unchanged.

Preprocessing tests separately prove exact BLS on the Rust-prepared curve and
bound integrated power changes from the flatten-input perturbation. Nonidentity
windows retain exact candidate metadata. The portable identity window at
`options.windowLength=3` preserves a documented roundoff-induced transit-time
counterexample. The explicit native SG backend now closes it: prepared arrays and
all four integrated search fields match exactly. Separate portable evidence
retains `cases[].candidateDifferences.transitTime` rather than hiding it behind an
epoch tolerance. This is a scoped native claim, not universal discrete candidate
parity for every backend/platform or full upstream convenience API.

## Binning: boundary mismatch resolved

The earlier interior-edge counterexample has been fixed in shared Rust kernel
`astro-lightcurve/0.2.0` and its TypeScript/Python consumers. The new
[independent bin suite and scope](bin-parity/README.md) cover 180 fresh native
comparisons, including complete Kepler/K2/TESS curves, exact/fractional boundaries,
dense adjacent-float grids, missingness, infinities, and exact source membership.
The [saved receipt](results/bin-algorithm-parity.json) records exact midpoint
`actual.time`, `.counts`, `.memberOffsets`, and `.memberSourceIndices`, with small
explicit reduction bounds for `.flux` and `.fluxError`.

The implementation now follows Astropy's compensated cumulative starts,
individually reconstructed ends, relative seconds, and global start-precedence
condition. Replacing the old right-closed comparison with a simple half-open rule
was insufficient. Upstream-rejected zero-span and some duplicate interior-edge
inputs remain explicitly tested robust extensions rather than parity successes.
Custom/irregular bins and other excluded APIs remain outside the scoped claim.
Browser/WASM integration has its own checks; see the operation README.

## Flatten: numerical scoped parity

The [independent flatten suite](flatten-parity/README.md) records 163 successful
public-array comparisons and ten rejection checks, with full multi-mission
curves, parameter sweeps, adversarial inputs, and observed native fit traces.
Historical benchmark tolerances remain unchanged. New high-condition filter
settings use a coefficient-operator error bound independent of observed output
residuals. The portable projection keeps an explicit constant-curve internal clipping
counterexample. An optional public native DGELSD/SciPy-compatible SG path now
passes all 163 cases within the original strict public-array budget, with exact
fit traces including that constant case. Source pins/licenses and the LP64 SG
component ABI are documented. This is not an all-platform bitwise claim.

## PLD: native backend scope and portable limitation

The [independent PLD suite](pld-parity/README.md) now covers 66 accepted
configurations and three shared rejections across Kepler/K2/TESS, including full
curves, active clipping, masks, solver layouts, and seeded propagated errors.
The explicit `native-accelerate` build matches all 66 error arrays exactly,
including nine seeded uncertainty controls. Of the flux arrays, 59 are exact and
seven satisfy a conditioning-derived roundoff bound capped at one millionth of
input measurement uncertainty; existing benchmark exact policies remain unchanged.

The portable default still has two K2 seeded uncertainty mismatches, preserved
in a receipt with `passed=false`. NumPy's large covariance SVD basis is backend
specific. The optional Rust primitive uses macOS's declared system Accelerate
inverse/SVD/BLAS APIs with no Python or Lightkurve calls at runtime. Its selected
backend appears in provider identity and receipts. This establishes no WASM or
portable seeded-draw parity; see both receipts and scope in the operation README.

## Sigma clipping: exact masks and selected columns

The [clipping suite](outliers-parity/README.md) checks 851 fresh oracle cases,
including full multi-mission curves and 600 threshold-adjacent controls. Both the
shared Rust kernel and production TypeScript now match original-order NumPy
spread reductions, direct lower/upper comparisons, and final rejection masks.
Masks and retained scientific columns/source indices are exact for the declared
positive symmetric sigma/five-iteration domain. Empty-input robust behavior and
unsupported estimator/asymmetric options are documented separately.

## Folding: exact centered phases and aligned columns

The [folding suite](fold-parity/README.md) records 202 exact fresh Lightkurve
comparisons and executes the same inputs against production TypeScript. The
shared Rust arithmetic already matched; TypeScript validation is now aligned.
Coverage includes full multi-mission observations, unsorted inputs, ties, wrap
boundaries, multiple time formats/origins, default epoch, missing measurements,
and empty input with an explicit epoch. Custom/normalized wrapping and engine
registration remain separate scope and integration gates.

## SFF: exact aligned outputs and native seeded errors

The [SFF suite](sff-parity/README.md) records 88 exact aligned-array comparisons
and separately identifies rejection, validation, and upstream-bug controls (109
cases total). It covers full multi-mission curves, synthetic signals, masks,
active clipping, solver layouts, missing errors, prior-only fits, and dense/sparse
seeded uncertainty propagation. Native seeded equality requires the explicit
`native-accelerate` backend; the portable singular-vector basis is not claimed
to reproduce NumPy's draws. Original-grid padding is a declared adapter contract,
not a claim that raw Lightkurve shapes always match. Two native centroid bugs
remain disclosed robust extensions. Existing benchmark policies are unchanged.

## Known-period transit: every stage and retained precision

The [transit suite](transit-parity/README.md) records 112 fresh comparisons across
all 27 stage fields, including full observations, active iterative clipping,
multiple masks/periods/epochs/bin widths, and long-window trace/error-bound checks.
The shared composition now retains `FoldedBinInput.time_parts` through binning;
rounding to `.time` between stages loses native TimeDelta state. Precise sorting
also distinguishes two-part phases whose displayed float64 values coincide.
Public scalar columns remain float64. Robust extension controls and browser
transport limitations are explicitly separate from successful oracle comparisons.

## CBV: real metrics, solver contracts, and optimizer regression

The [CBV suite](cbv-parity/README.md) covers Gaussian-prior, ElasticNet and
optimized correction, with masks, priors, missingness, interpolation, external
vectors, seeded errors, and actual resident-neighbor scoring. It removes the
former constant underfit metric and obsolete independent LS approximation.
Historical Gaussian-prior output remains exact. A previously divergent
stochastic optimizer is now an exact selected-alpha/flux regression after the
shared LS primitive ordering fixes. Resident `options.neighbor_flux` is required
for enabled underfit scoring; no network acquisition belongs inside timed science.
Native seeded/Gram arithmetic requires the explicit backend, and diagnostics/
automatic neighbor acquisition remain outside the supported numerical contract.

## Lomb–Scargle: certified native domains and a closed Nyquist regression

The [LS suite](lomb-scargle-parity/README.md) records 161 certified native cases
plus 47 rejection checks. It covers full observations, synthetic signals/noise,
preprocessing, multiple grids, and the explicit-frequency helper used by CBV.
Historical `rtol=1e-12, atol=1e-13` remains unchanged. New held-out domains have an
input-derived normal-equation/FFT roundoff envelope capped at 0.1% of input RMS
variability, with strict-policy exceedances separately recorded.

Native weighted centering, absolute-time rephasing, multiplication/scatter order,
and four-lane complex reduction now follow the actual Astropy path. The formerly
uncertified exact-Nyquist example passes the original strict policy; the native
receipt has `parityComplete=true`. No additional FFT dependency was needed.
The portable implementation now has a conditioning-triggered faithful-scatter
fallback too: both profile receipts have `parityComplete=true`, 161 certified
cases, and no uncertified counterexample. The fallback preserves the normal fast
path. Platform-specific library/compiler builds still require fresh execution.
