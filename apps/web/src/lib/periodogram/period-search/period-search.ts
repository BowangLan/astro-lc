/*! Automatic BLS frequency grid adapted from Lightkurve, MIT License; see LICENSE.
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/periodogram.py
 * Box-model and floating-mean sinusoidal weighted fits are independent implementations.
 * BLS uses five phase bins per shortest trial duration, not Astropy numerical parity.
 */
import { flattenLightCurve } from "../../lightcurve/flatten/flatten-lightcurve";
import { median, modulo, solveLinear } from "./period-search-numerics";
import type { FluxInput, PeriodSearchOptions, PeriodSearchResult } from "./period-search-types";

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
  if (input.time.length < 5)
    throw new Error("Period search needs at least five usable observations.");
  if (
    input.flux.length !== input.time.length ||
    input.sourceIndices.length !== input.time.length ||
    (input.fluxError && input.fluxError.length !== input.time.length)
  )
    throw new Error("Flux input columns must have matching lengths.");
  for (let i = 0; i < input.time.length; i++) {
    if (!Number.isFinite(input.time[i]) || !Number.isFinite(input.flux[i]))
      throw new Error("Period search requires finite time and flux values.");
    if (i && input.time[i] < input.time[i - 1])
      throw new Error("Period search requires timestamps sorted in ascending order.");
  }
  // A polynomial projection can introduce a few ulps of artificial variation.
  // Reject constant source measurements before flattening creates such noise.
  if (input.flux.every((value) => value === input.flux[0]))
    throw new Error("This flux layer is constant; there is no periodic signal to search.");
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
  const power = new Float64Array(period.length),
    transitTime = new Float64Array(period.length),
    duration = new Float64Array(period.length);
  transitTime.fill(curve.time[0]);
  for (let trial = 0; trial < period.length; trial++) {
    const p = period[trial];
    if (options.method === "bls") {
      const bins = Math.ceil((p / Math.min(...options.durations)) * 5);
      if (bins > 100000)
        throw new Error(
          "BLS phase grid exceeds 100,000 bins per period. Reduce maximum period or increase the shortest transit duration.",
        );
      const binWidth = p / bins,
        count = new Float64Array(bins),
        sum = new Float64Array(bins);
      let total = 0;
      for (let i = 0; i < curve.time.length; i++) {
        const bin = Math.min(
          bins - 1,
          Math.floor(modulo(curve.time[i] - curve.time[0], p) / binWidth),
        );
        count[bin] += weights[i];
        sum[bin] += weights[i] * centered[i];
        total += weights[i] * centered[i];
      }
      let best = 0;
      for (const d of options.durations) {
        if (d >= p) continue;
        const width = Math.max(1, Math.min(bins - 1, Math.round(d / binWidth)));
        let insideWeight = 0,
          insideSum = 0;
        for (let b = 0; b < width; b++) {
          insideWeight += count[b];
          insideSum += sum[b];
        }
        for (let start = 0; start < bins; start++) {
          const outsideWeight = weightSum - insideWeight;
          if (insideWeight > 0 && outsideWeight > weightSum * 1e-12) {
            const depth = (total - insideSum) / outsideWeight - insideSum / insideWeight;
            const score = depth > 0 ? 0.5 * depth * depth * insideWeight : 0;
            if (score > best) {
              best = score;
              duration[trial] = width * binWidth;
              transitTime[trial] = curve.time[0] + modulo((start + width / 2) * binWidth, p);
            }
          }
          const entering = (start + width) % bins;
          insideWeight += count[entering] - count[start];
          insideSum += sum[entering] - sum[start];
        }
      }
      power[trial] = best;
    } else {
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
          "BLS uses a binned box search (5 phase bins per shortest duration); power is box-model log-likelihood improvement.",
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
