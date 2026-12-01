/*! Automatic BLS frequency grid adapted from Lightkurve, MIT License; see LICENSE.
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/periodogram.py
 * Floating-mean sinusoidal weighted fits are independently implemented.
 */
import { flattenLightCurve } from "../../lightcurve/flatten/flatten-lightcurve";
import { validatePeriodSearchInput } from "./period-search-validation";
import { searchBls } from "./bls-search";
import { median, solveLinear } from "./period-search-numerics";
import type { FluxInput } from "../../lightcurve/light-curve-data";
import type { PeriodSearchOptions, PeriodSearchResult } from "./period-search-types";

export const maximumTrialCount = 75000;
const maximumSampleTrials = 250_000_000;

export function periodGrid(input: FluxInput, options: PeriodSearchOptions): Float64Array {
  const span = input.time.at(-1)! - input.time[0];
  if (!(span > 0)) throw new Error("Period search needs observations at different times.");
  const gaps = Array.from(input.time.slice(1), (value, i) => value - input.time[i]).filter(
    (value) => value > 0,
  );
  const cadence = median(gaps);
  const durations = options.durations;
  if (!durations.length || durations.some((value) => !(value > 0) || !Number.isFinite(value)))
    throw new Error("Transit durations must be finite positive values in days.");
  const shortest = Math.min(...durations),
    longest = Math.max(...durations);
  const minimum =
    options.minimumPeriod ??
    (options.method === "bls" ? Math.max(4 * cadence, longest + cadence) : 2 * cadence);
  const maximum = options.maximumPeriod ?? span / 3;
  if (!(minimum > 0) || !(maximum > minimum) || !Number.isFinite(minimum + maximum))
    throw new Error(
      "Maximum period must exceed the positive minimum period. Set a wider range or load a longer observation.",
    );
  if (!(options.frequencyFactor > 0) || !Number.isFinite(options.frequencyFactor))
    throw new Error("Frequency factor must be finite and positive.");
  if (options.method === "bls" && shortest >= minimum)
    throw new Error("The shortest transit duration must be below the minimum period.");
  const step =
    options.method === "bls"
      ? (options.frequencyFactor * shortest) / span ** 2
      : options.frequencyFactor / (5 * span);
  const count = 1 + Math.floor((1 / minimum - 1 / maximum) / step);
  if (count < 2)
    throw new Error(
      "This grid has fewer than two trial periods. Reduce the frequency factor or widen the period range.",
    );
  if (count > maximumTrialCount || count * input.time.length > maximumSampleTrials)
    throw new Error(
      `Search is too large (${count.toLocaleString()} trials × ${input.time.length.toLocaleString()} samples). Increase the frequency factor or narrow the period range; no trials have been silently removed.`,
    );
  return Float64Array.from({ length: count }, (_, i) => 1 / (1 / minimum - step * i));
}

export function searchPeriods(input: FluxInput, options: PeriodSearchOptions): PeriodSearchResult {
  validatePeriodSearchInput(input);
  const curve = options.flatten
    ? flattenLightCurve(input, { windowLength: options.windowLength }).curve
    : input;
  const period = periodGrid(curve, options);
  const weighted = Boolean(curve.fluxError?.every((value) => Number.isFinite(value) && value > 0));
  const weights = Float64Array.from(curve.time, (_, i) =>
    weighted ? 1 / curve.fluxError![i] ** 2 : 1,
  );
  const weightSum = weights.reduce((sum, value) => sum + value, 0);
  if (!Number.isFinite(weightSum))
    throw new Error("Flux uncertainties are too small for a stable weighted search.");
  const baseline = median(curve.flux);
  const centered = Float64Array.from(curve.flux, (value) => value - baseline);
  const mean = centered.reduce((sum, value, i) => sum + value * weights[i], 0) / weightSum;
  const variance = centered.reduce((sum, value, i) => sum + weights[i] * (value - mean) ** 2, 0);
  if (!(variance > 0))
    throw new Error("This flux layer is constant; there is no periodic signal to search.");
  const bls =
    options.method === "bls"
      ? searchBls(
          Float64Array.from(curve.time, (value) => value - curve.time[0]),
          centered,
          weights,
          period,
          options.durations,
        )
      : null;
  const power = bls?.power ?? new Float64Array(period.length),
    transitTime = bls?.transitTime ?? new Float64Array(period.length),
    duration = bls?.duration ?? new Float64Array(period.length);
  if (bls) {
    for (let i = 0; i < transitTime.length; i++) transitTime[i] += curve.time[0];
  } else {
    transitTime.fill(curve.time[0]);
    for (let trial = 0; trial < period.length; trial++) {
      const p = period[trial];
      const normal = [
          [0, 0, 0],
          [0, 0, 0],
          [0, 0, 0],
        ],
        rhs = [0, 0, 0];
      for (let i = 0; i < curve.time.length; i++) {
        const angle = (2 * Math.PI * (curve.time[i] - curve.time[0])) / p;
        const row = [1, Math.cos(angle), Math.sin(angle)],
          value = centered[i] - mean;
        for (let j = 0; j < 3; j++) {
          rhs[j] += weights[i] * value * row[j];
          for (let k = 0; k < 3; k++) normal[j][k] += weights[i] * row[j] * row[k];
        }
      }
      const fit = solveLinear(
        normal.map((row) => row.map((value) => value / weightSum)),
        rhs.map((value) => value / weightSum),
      );
      power[trial] = fit
        ? Math.max(
            0,
            Math.min(1, fit.reduce((sum, value, i) => sum + value * rhs[i], 0) / variance),
          )
        : 0;
    }
  }
  let bestIndex = 0;
  for (let i = 1; i < power.length; i++) if (power[i] > power[bestIndex]) bestIndex = i;
  if (!(power[bestIndex] > 0))
    throw new Error("No finite positive-power period was found for this flux layer.");
  const warnings =
    options.method === "bls"
      ? [
          "BLS uses the Astropy fast box search (10 phase bins per shortest duration); power is box-model log-likelihood improvement.",
        ]
      : [
          "Lomb–Scargle uses a floating-mean sinusoid; power is the fraction of weighted variance explained.",
        ];
  if (!weighted)
    warnings.push("Flux uncertainties are missing or invalid; this search uses equal weights.");
  return {
    curve,
    period,
    power,
    transitTime,
    duration,
    bestIndex,
    weighting: weighted ? "weighted" : "unweighted",
    warnings,
  };
}
