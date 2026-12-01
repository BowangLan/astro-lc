# Lomb–Scargle TESS grid1024 investigation

Baseline: `7dd04fb`. Case: `lomb-scargle-tess-grid1024`. The semantic parity fix is verified, but **strict validation still reports `mismatch`**, not passing.

## Root cause and evidence

Only `validationOutput.fields.power` differed (all 1,024 elements initially). `validationOutput.fields.period` was exact. At index 0, Lightkurve returned `1.0914582889864803`; baseline TypeScript returned `0.0002169417772312944`.

Installed sources inspected: Lightkurve 2.6.0, Astropy 8.0.3, NumPy 2.5.5, SciPy 1.18.1, in `/Users/bowanglan/dev/astro-lc/apps/api/.venv/lib/python3.12/site-packages/`:

- `lightkurve/periodogram.py`, `LombScarglePeriodogram.from_lightcurve`: constructs `LombScargle(time, flux, normalization="psd")` **without `lc.flux_err`**, then computes `sqrt(psd) * sqrt(4 / n)` for amplitude. [Pinned source](https://github.com/lightkurve/lightkurve/blob/3d79898eff31b261189bd936d4fad8d2f2e4610a/src/lightkurve/periodogram.py).
- `astropy/timeseries/periodograms/lombscargle/implementations/fast_impl.py`: floating mean, equal normalized weights when `dy=None`, PSD normalization. Astropy 8 changed `lombscargle_fast.algorithm` from `fasper` to `lra`. [Pinned source](https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/fast_impl.py).
- The adjacent `utils.py` implements rank-adaptive Chebyshev/Bessel low-rank NUFFT, default `eps=5e-13`, `np.dot`, scattering, and `np.fft.ifft(..., norm="forward")`. [Pinned source](https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/utils.py). NumPy uses PocketFFT; SciPy and RNG are not used by this LS path.

Baseline TypeScript instead used `1 / curve.fluxError[i] ** 2` weights, direct three-parameter sinusoidal normal equations, and explained-variance normalization. This was a mathematically valid, documented alternative, **not an algebraic solver bug**, but it was incompatible with the reference API's scientific output. Native slow weighted standard power at index 0 is `0.00021694177723129214`, reproducing that baseline meaning. Native slow unweighted amplitude at index 0 is `1.091458288980125`.

No input/adapter defect was found. Prepared `data.time.dtype` is `float64`; `data.flux.dtype` and `data.fluxError.dtype` are `float32`. Both providers promote flux/error to float64 before this operation. `LombScargle._trel.value` equals `data.time.values - data.time.values[0]` exactly. The native mean `np.dot(w, y)` and TypeScript mean both equal `23126.130387306213`. Native `lc.flux_err.value` ranges from `17.081228256225586` to `19.250356674194336`, explaining why weighting also changes the spectrum. No stochastic step occurs.

Fast LS reconstructs its ascending frequency grid from `f0 = 0.10092818759159727`, `df = 0.001856375183195036`, `Nf = 1024`. Reconstruction differs from the reciprocals of the saved periods by at most `1.1901590823981678e-13`, so merely changing direct LS normalization would still evaluate slightly different frequencies. Native fast versus slow amplitude differs by up to `1.855426923214054e-11` on this case.

## Change

Production LS now follows the reference's equal-weight floating-mean amplitude contract and Astropy 8's low-rank NUFFT, including frequency reconstruction, FFT sizing, Bessel series, rank selection, and separate PSD/amplitude rescaling. For this case, both implementations use FFT length 4,096 and rank 14 (`gamma = 0.4999983738769629` for the first-harmonic sums). The new independent mixed-radix FFT and the port are entirely TypeScript/browser-compatible. Pinned attribution and upstream licenses accompany the implementation.

`PeriodSearchResult.weighting` is now `"unweighted"` for LS. `AstroPeriodogramResult.powerNormalization` is now `"amplitude"`; `AstroPeriodogramResult.powerUnit` follows `input.fluxUnit` or is `"relative"` after flattening. UI help and benchmark notes describe these semantics. The cached manifest remains untouched; its old `cases[].notes` text describes the baseline. BLS calculations and outputs remain unchanged.

## Residual difference isolated

The six native `trig_sum` outputs (`Sh`, `Ch`, `S`, `C`, `S2`, `C2` in `fast_impl.py`) were captured outside timing and compared with `lombScargleTrigSum` on identical shifted times, weights, and grid parameters. Maximum absolute discrepancies are `3.1086244689504383e-15` for `Ch`/`Sh`, `1.4072944198861848e-16` for `C`, `1.2576745200831851e-16` for `S`, `1.1362438767648086e-16` for `C2`, and `9.540979117872439e-17` for `S2`.

Replaying **native moments** through the TypeScript tangent, floating-mean, PSD, and amplitude formulas reproduces all 1,024 native powers exactly. Replaying **TypeScript moments** reproduces all 851 residual mismatches and their maximum error. This localizes the remaining difference to floating-point LRA moment construction (complex exponential, matrix/reduction, and FFT evaluation order), rather than normalization, weighting, grid, or output serialization. NumPy's complex/BLAS/PocketFFT operations and this scalar TypeScript FFT do not promise identical last bits. No rounding, comparator tolerance, field omission, fixture-specific constants, or native runtime workaround was introduced.

## Verification

From this checkout, the final actual two-provider run was:

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv \
  bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case lomb-scargle-tess-grid1024 --warmup 1 --samples 5 \
  --min-sample-ms 25 --max-batch-iterations 10 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/lomb-scargle-tess-grid1024-final-investigation.json
```

Saved final fields:

- Both providers' `results[].status`: `"ok"`; native `results[].validation.status`: `"reference"`.
- TypeScript `results[].validation.status` and case `validation[0].status`: `"mismatch"`.
- `results[0].validation.differences[0].field`: `"validationOutput.fields.power"`; `.mismatchCount`: **851/1024**. Both columns have length 1,024; no fields are absent.
- `.firstMismatch.index`: **1**; `.referenceValue`: **1.007934710780765**; `.actualValue`: **1.0079347107807652**.
- Derived maximum absolute power error: **5.329070518200751e-15**, at index 860. Derived maximum relative power error: **1.103911977721547e-14**.
- `validationOutput.fields.period`: exact for all 1,024 values. Canonical maximum-power index: 1017 in both providers.
- `validationCounts`: `exact=0`, `mismatch=1`, `unavailable=0`, `not-compared=0`. CLI exit code: **1**, as required for strict mismatches.

The short baseline reproduction and first corrected run are saved beside the final report as `lomb-scargle-tess-grid1024-before-investigation.json` and `lomb-scargle-tess-grid1024-after-investigation.json`. Corrected short/long runs produce identical validation columns despite different warmup/sample counts. Raw inputs, intermediates, and generated benchmark reports are uncommitted.

Checks passed:

```sh
bun test apps/web/tests/lomb-scargle.test.ts apps/web/tests/period-analysis.test.ts \
  apps/web/tests/period-analysis-runtime.test.ts apps/web/tests/astro-engine.test.ts
apps/web/node_modules/.bin/tsc --noEmit -p apps/web/tsconfig.json
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv bun run benchmark:astro:test
```

The focused tests passed 47/47; benchmark infrastructure passed 8 Bun tests and 29 Python tests (including benchmark TypeScript compilation). Targeted Oxlint, Oxfmt checking, and `git diff --check` passed. React Doctor on changed files returned 100/100 with no issues.

Remaining risks: LS power is intentionally an API behavior change from weighted variance fraction to equal-weight physical amplitude. Callers depending on weighting or dimensionless `[0,1]` power must use the declared result metadata. Exact binary parity with NumPy remains unresolved and honestly flagged. The fast approximation targets Astropy 8's default; older Astropy defaults use a different approximation. No browser performance claim follows from the native Bun benchmark.
