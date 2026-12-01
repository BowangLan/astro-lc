# Fold TESS period-3 parity

## Finding

Baseline `afdd2d876ffc5a4992ca8919727efd0dff4d47f4` reproduces the `fold-tess-period3`
mismatch on the prepared 4,096-cadence TESS Sector 2 light curve (`tess-curve-4096`,
`manifest.cases[].options`: `period: 3.0`, `epoch: 1354.1074113410245`,
`dataset.timeMetadata`: `{unit: "d", format: "btjd", scale: "tdb", referenceBjd: 2457000}`).
Environment: macOS ARM64, Bun 1.3.11, CPython 3.12.8, Lightkurve 2.6.0,
Astropy 8.0.3, NumPy 2.5.5, SciPy 1.18.1; one numerical thread.

In the baseline comparison against `lightkurve` 2.6.0:

- `validationOutput.fields.time` differs on **2,464 / 4,096** entries.
  - First differing entry is index `0` (input cadence position `2850`,
    `validationOutput.fields.sourceIndices[0]`: `2850`,
    `validationOutput.fields.originalTime[0]`: `1373.6098912240086`): native
    `-1.4975201170159373` vs baseline TypeScript `-1.497520117015938`
    (absolute difference `6.661338147750939e-16`).
  - Maximum absolute difference is at index `520`: native
    `-1.0864466486543771` vs baseline TypeScript `-1.0864466486543733`
    (absolute difference `3.774758283725532e-15`).
- `validationOutput.fields.originalTime`, `.flux`, `.fluxError`,
  `.sourceIndices`, `.period`, and `.epoch` already match all entries at zero
  tolerance.

This is a production numerical-order parity defect in `foldLightCurve`, not an
adapter defect, dtype issue (`dataset.time.dtype` is `float64` on both sides),
or unavailable output.

## Root cause and intermediate evidence

Inspected the installed Lightkurve 2.6.0 and Astropy 8.0.3 sources in
`/Users/bowanglan/dev/astro-lc/apps/api/.venv`:

- `lightkurve/lightcurve.py:LightCurve.fold` (lines 1137–1214) converts scalar
  `period` to `period * u.day`, constructs
  `epoch_time = Time(epoch_time, format=self.time.format, scale=self.time.scale)`
  (`btjd`, `tdb`), sets `epoch_phase = 0 * u.day`, delegates to
  `super().fold(...)` (`TimeSeries.fold`), preserves `time_original`, and sorts
  stably with `lc.sort("time")`.
- `astropy/timeseries/sampled.py:TimeSeries.fold` (lines 207–269) converts the
  period to seconds (`period_sec = period.to_value(u.s)`), evaluates
  `relative_time_sec = ((self.time - epoch_time).sec + epoch_phase_sec + (period_sec - wrap_phase)) % period_sec - (period_sec - wrap_phase)`
  with default `wrap_phase = period_sec / 2`, and converts back to days via
  `folded_time = TimeDelta(relative_time_sec * u.s)`.
- `astropy/time/core.py:Time.__sub__` (lines 2626–2686) and
  `astropy/time/formats.py:TimeFromEpoch.set_jds` / `TimeDeltaNumeric.to_value`
  represent each time in two-part Julian Date `(jd1, jd2)` normalized by
  `astropy/time/utils.py:day_frac`. For same-scale BTJD/BKJD times, the common
  integer epoch offset (`2457000` or `2454833`) cancels in `jd1 - epoch.jd1`;
  `TimeDeltaSec.to_value` then multiplies `jd1` and `jd2` by `86400` separately
  before summing.
- `astropy/time/formats.py:TimeFormat._check_val_type` (lines 331–376) passes
  `relative_time_sec * u.s` through `astropy/time/utils.py:quantity_day_frac`
  (lines 79–119) into `day_frac(val, 0.0, divisor=86400.0)` using Shewchuk
  `two_sum` / `two_product` compensated division; `TimeDeltaJD.to_value` then
  returns `jd1 + jd2` (serialized by `lightkurve-provider.py` into
  `validationOutput.fields.time`).

Three distinct floating-point behaviors separated baseline TypeScript
(`modulo(time - epoch + period / 2, period) - period / 2` in days) from native
Lightkurve/Astropy on `fold-tess-period3` (intermediates saved in ignored
`.cache/astro-benchmark/runs/fold-tess-period3-investigation-intermediates.json`):

1. **Seconds-domain wrapping instead of day-domain wrapping**: Shifting, taking
   the remainder modulo `period * 86400`, and centering in seconds instead of
   days accounts for the bulk of the 2,464 baseline mismatches.
2. **NumPy single-step remainder vs unconditional double modulo**: Even in
   seconds, `((x % p) + p) % p` adds `p` to already-positive remainders before
   the second remainder, dropping low mantissa bits on **8 / 4,096** cadences.
   NumPy's `%` only adds the divisor when the remainder is negative.
3. **Compensated seconds-to-days division in `TimeDelta(seconds * u.s).jd`**:
   Plain `wrappedSeconds / 86400` disagrees with `day_frac(wrappedSeconds, 0,
   divisor=86400)` followed by `jd1 + jd2` on **11 / 4,096** cadences.

Representative native intermediates from `fold-tess-period3` (derived from the
unchanged `tess-curve-4096` input with `period = 3.0`, `epoch = 1354.1074113410245`):

| Cadence (`sourceIndices` / sorted index) | `originalTime` (BTJD) |    Baseline day phase | Native `wrappedSeconds` | Plain `wrappedSeconds / 86400` | Native `TimeDelta.jd` (`validationOutput.fields.time`) | Mechanism isolated                                                            |
| ---------------------------------------- | --------------------: | --------------------: | ----------------------: | -----------------------------: | -----------------------------------------------------: | ----------------------------------------------------------------------------- |
| `2850` / `0`                             |  `1373.6098912240086` |  `-1.497520117015938` |   `-129385.73811017699` |          `-1.4975201170159373` |                                  `-1.4975201170159373` | Day vs seconds wrapping                                                       |
| `43` / `2399`                            |  `1354.3782394753505` | `0.27082813432593866` |      `23399.5508057611` |          `0.27082813432593866` |                                  `0.27082813432593866` | `((sh % p) + p) % p` yields `152999.55080576113` -> phase `0.270828134325939` |
| `2319` / `3639`                          |  `1370.2474300756255` |  `1.1400187346009716` |     `98497.61866952386` |           `1.1400187346009705` |                                   `1.1400187346009707` | `day_frac(..., divisor=86400)` gives `(1.0, 0.14001873460097058)`             |

On `fold-tess-period3` specifically, `(time - epoch) * 86400` matches
`(Time(time) - Time(epoch)).sec` on all 4,096 cadences because `time` and
`epoch` share the same magnitude (`1354.1`–`1381.5` BTJD). General inputs with
distant epochs or mixed magnitudes still require Astropy's two-part `(jd1, jd2)`
subtraction and separate seconds multiplication.

## Fix

- Added `apps/web/src/lib/lightcurve/fold/fold-time-arithmetic.ts` implementing
  Astropy 8.0.3's `splitFoldDays` (`day_frac` with Shewchuk `two_sum`,
  `two_product`, `split`, and ties-to-even rounding), `elapsedFoldSeconds`
  (two-part day subtraction and separate `86400` products), and
  `foldSecondsToDays` (compensated `divisor = 86400` split followed by
  `day + fraction`).
- Updated `apps/web/src/lib/lightcurve/fold/fold-lightcurve.ts` to compute
  folded phases in seconds with `elapsedFoldSeconds`, add zero epoch phase and
  half period, adjust only negative remainders (`if (remainder < 0) remainder += periodSeconds`),
  convert back via `foldSecondsToDays`, and preserve stable tie ordering and
  input immutability.
- Added `apps/web/src/lib/lightcurve/fold/LICENSE-ASTROPY` (byte-identical to
  installed Astropy 8.0.3 `LICENSE.rst`) and pinned upstream GitHub source links
  in both TypeScript headers to Astropy v8.0.3 commit
  `b31ef844b284a16ce40ad44468de233ccf8be052` (`sampled.py`, `utils.py`,
  `core.py`, `formats.py`).
- Added synthetic regression tests in `apps/web/tests/fold-lightcurve.test.ts`
  verified against installed Lightkurve 2.6.0 / Astropy 8.0.3 covering decimal
  days with negative elapsed times, BTJD/BKJD reference cancellation, distant
  epochs, wrap boundaries and tie order, default epoch and absent
  uncertainties, end-to-end compensated seconds-to-days and positive-remainder
  preservation, helper invariants, and invalid period/epoch/empty-input
  handling.

No output rounding, tolerance relaxation, adapter changes, or fixture-specific
constants were introduced.

## Verification

Strict two-provider benchmark command (reusing the prepared manifest and
installed scientific environment):

```sh
UV_PROJECT_ENVIRONMENT=/Users/bowanglan/dev/astro-lc/apps/api/.venv   bun run benchmark:astro run   --manifest /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/manifest.json   --case fold-tess-period3 --warmup 0 --samples 1 --min-sample-ms 1   --max-batch-iterations 1 --threads 1   --output /Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/fold-tess-period3-investigation-verified.json
```

The command exited `0`. In the saved report
`/Users/bowanglan/dev/astro-lc/.cache/astro-benchmark/runs/fold-tess-period3-investigation-verified.json`:

- `counts` is `{"ok": 2, "unsupported": 0, "error": 0}`.
- `validationCounts` is
  `{"exact": 1, "mismatch": 0, "unavailable": 0, "not-compared": 0}`.
- `validation[0].status` is `"exact"` (`referenceProviderId: "lightkurve"`,
  `referenceVersion: "2.6.0"`).
- The `typescript` entry in `results[]` has `status: "ok"`,
  `validation.status: "exact"`, and `validation.differences: []`.
- The `lightkurve` entry in `results[]` has `status: "ok"` and
  `validation.status: "reference"`.
- All 4,096 elements of `validationOutput.fields.time`, `.originalTime`,
  `.flux`, `.fluxError`, `.sourceIndices`, and the scalar `.period` and
  `.epoch` entries match at zero tolerance.

Unit, lightcurve, engine, typecheck, lint, and formatting checks all pass;
scientific inputs and generated benchmark reports remain uncommitted.

## Residual scope and caveats

No residual mismatch remains in `fold-tess-period3`. This verification covers
centered, unnormalized folding (`epoch_phase = 0`, `wrap_phase = period / 2`,
`normalize_phase = False`) in linear same-scale day coordinates (BTJD, BKJD, JD
with `scale = "tdb"`) on the installed Lightkurve 2.6.0 / Astropy 8.0.3
runtime. It does not claim zero-tolerance parity for cross-scale time
conversions (such as leap-second UTC arithmetic), non-zero `epoch_phase`,
custom `wrap_phase`, normalized dimensionless phases (`normalize_phase=True`),
or non-finite input timestamps.
