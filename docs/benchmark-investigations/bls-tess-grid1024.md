# BLS TESS grid1024 investigation

Baseline: `7dd04fb29c1d5c0e929b8eecdb61c0f33d85ae0a`. Environment: macOS
ARM64, Bun 1.3.11, CPython 3.12.8, Lightkurve 2.6.0, Astropy 8.0.3,
NumPy 2.5.5, SciPy 1.18.1; one numerical thread.

## Root causes and fix

The baseline replay reproduced the original mismatches:

- `validationOutput.fields.power`: 1,024 different elements; index 0 was
  native `34.953513941525905`, TypeScript `41.81505757029283`.
- `validationOutput.fields.duration`: 1,023 different elements; index 1 was
  native `0.1`, TypeScript `0.09624317787732778`.
- `validationOutput.fields.transitTime`: 1,023 different elements; index 1 was
  native `1354.1169468160624`, TypeScript `1354.1170356588123`.
- `validationOutput.fields.period`: all 1,024 elements already exact.

Lightkurve's `BoxLeastSquaresPeriodogram.from_lightcurve()` delegates to Astropy's
`BoxLeastSquares.power()` with defaults `method="fast"`, `objective="likelihood"`,
`oversample=10`. The baseline TypeScript implementation searched a different
phase grid: five bins per shortest duration, with bin width adjusted to divide each
period exactly. It used circular sliding sums instead of Astropy's padded prefix
sums, different candidate boundaries, a relative outside-weight cutoff, and a
different likelihood multiplication order. These are algorithm/numerical-order
mismatches, not a period-grid or benchmark-adapter defect.

`bls-search.ts` now ports Astropy's fast search: fixed
`binDuration = min(durations) / 10`, rounded duration widths, upstream phase padding
(including its partial-last-bin convention), prefix differences, absolute
`Number.EPSILON` weight checks, first-winner tie handling, and
`0.5 * insideWeight * depth * depth` multiplication order. The wrapper restores
`curve.time[0]` to the derived relative `transitTime` values. It rejects durations
exceeding the smallest period instead of silently skipping them. Allocation limits
remain explicit. Lomb–Scargle calculations and the shared period grid are unchanged.

The port links the original [bls.c](https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/bls.c)
and [core.py](https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/core.py)
at Astropy v8.0.3 commit `b31ef844b284a16ce40ad44468de233ccf8be052` and includes
`ASTROPY_LICENSE`. The pinned `bls.c` is byte-identical to the installed source
(SHA-256 `c278224544ab517de9089183779de5dec7e6e3137ad7d68ac1744be1cb3fda56`).

## First-port floating-point difference (resolved in follow-up)

The first port's saved comparison reported **mismatch**, solely for
`validationOutput.fields.power`: 687 / 1,024 values differ. Index 0 is native
`34.953513941525905`, TypeScript `34.95351394152591`. Maximum absolute difference
is `4.263256414560601e-13`; maximum relative difference is
`4.646223119265791e-15`; maximum distance is 32 ULPs. All 1,024 values in each of
`validationOutput.fields.period`, `.duration`, and `.transitTime` are exact.

This residual was reproducibly compiler contraction:

1. Disassemble installed `bls/_impl.abi3.so` with
   `objdump --disassemble-symbols=_run_bls,_compute_objective`. ARM64 `fmadd`
   instructions occur in `sum_y += y[i] * ivar[i]`, phase wrapping, bin sums,
   and phase-center calculation. The first port used separate multiplication
   and addition operations.
2. Build the unchanged installed `bls/bls.c` twice using
   `clang -O3 -shared -fPIC -ffp-contract=off bls.c -o /tmp/bls-unfused.dylib`
   and the same command with `-ffp-contract=on` for `/tmp/bls-fused.dylib`.
3. Call each library's `run_bls` via `ctypes` with the same contiguous float64
   inputs used by installed `BoxLeastSquares.power`: relative times minus their
   minimum, median-centered flux, inverse squared errors, the shared periods,
   durations `[0.1, 0.2]`, oversample 10, likelihood flag 1. Compare its first
   output array directly to the saved `validationOutput.fields.power` arrays.
   Unfused C matched the first TypeScript port **1,024 / 1,024**; fused C matched
   installed Astropy **1,024 / 1,024**, differing from that port at the same 687 indices.

For example, C's derived `sum_y` is `-53.426751717579926` when fused and
`-53.42675171757992` when unfused. Both derive `sum_ivar = 12.880346344469883`.
Dataset `flux.dtype` and `fluxError.dtype` are float32; both adapters promote
these exact values to float64 before BLS. Both compute median flux
`23130.6650390625`. Astropy's derived `_trel` values equal TypeScript's
`curve.time[i] - curve.time[0]` for every input sample. The native call path uses
NumPy preparation and Astropy C, not SciPy or RNG; resetting the seed cannot
explain this deterministic difference. All four scientific output columns are
available; no capability difference or adapter correction is involved.

## Follow-up fix

The existing portable, correctly rounded `fusedMultiplyAdd` in
`lib/numerics/ieee754/ieee754-arithmetic.ts` now reproduces exactly the four
contracted native `run_bls` operations:

- Derived weighted `total`: `fma(centered[i], weights[i], total)`.
- Derived phase: `fma(-period, floor(time[i] / period), time[i])`.
- Derived weighted phase-bin `sum[bin]`: `fma(centered[i], weights[i], sum[bin])`.
- Derived transit phase: `fma(start, binDuration, 0.5 * duration[trial]) % period`.

Weight accumulation, prefix sums, divisions, duration multiplication, and all
likelihood multiplications remain plain operations, as in the installed native
instruction sequence. No common inputs, output fields, comparison tolerances, or
fixtures were changed. Production remains entirely portable TypeScript. The new
synthetic regression uses nonbinary flux and uncertainties; it failed at three
of four power values before the fix and passes exactly afterward.

There are no remaining mismatches in this case. Explicit contraction targets the
verified ARM64 Astropy build; builds with different compiler contraction/reduction
policies may still differ. Software FMA adds runtime cost (the saved TypeScript
`results[].summary.medianMs` is about 113 ms versus about 9 ms natively in this
run). The ten-bin search still reaches the existing 100,000-bin allocation guard
sooner than the former five-bin approximation for extreme period/duration ratios.

## Verification

Synthetic Astropy-derived regression tests cover weighted/unweighted likelihood,
phase padding, duration quantization, tie order, epoch restoration, input
immutability, invalid uncertainties/durations, allocation guards, and an
FMA-sensitive weighted case. No cached
science data or generated JSON reports are committed.

Passed: `bun test apps/web/tests/bls-search.test.ts apps/web/tests/period-analysis.test.ts apps/web/tests/period-analysis-runtime.test.ts`
(32 tests); `bun test apps/web/tests/ieee754-arithmetic.test.ts` (5 tests); `UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv bun run benchmark:astro:test`
(8 Bun tests, 29 Python tests, benchmark typecheck); web `tsc --noEmit`;
scoped `oxlint`, `oxfmt --check`, and `git diff --check`.

Final benchmark command (both providers, unchanged cached inputs):

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv bun run benchmark:astro run \
  --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json \
  --case bls-tess-grid1024 --warmup 1 --samples 5 --min-sample-ms 25 \
  --max-batch-iterations 100 --threads 1 \
  --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/bls-tess-grid1024-fma-verified-6d749fc7.json
```

Saved `results[].status` is `ok` for both providers; TypeScript's
`results[].validation.status` and `validation[0].status` are `exact`.
`validationCounts` is `{exact: 1, mismatch: 0, unavailable: 0, not-compared: 0}`.
`validation[0].comparisons[0].differences` is empty. Every element of
`validationOutput.fields.period`, `.power`, `.duration`, and `.transitTime`
matches exactly (1,024 values per field). The CLI exits 0. The earlier baseline,
first-port, and pre-FMA verification reports remain beside this uniquely named
report. The cached manifest's historical BLS note still describes the baseline;
repository notes now describe the port and explicit contraction.
