/*! Adapted from Astropy, BSD-3-Clause; see ASTROPY_LICENSE.
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/bls.c
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/core.py
 */
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";

/** Astropy's fast BLS likelihood objective, with its default ten-bin oversampling.
 * Inputs are relative days, median-centered flux, and inverse flux variances.
 * Keep prefix sums, phase padding, loop order and likelihood multiplication order
 * aligned with run_bls; changing them changes the fitted model or floating point.
 * Explicit FMA follows the contracted operations in the native arm64 build;
 * prefix sums, weight sums, divisions and likelihood products stay unfused.
 */
export function searchBls(
  time: Float64Array,
  centered: Float64Array,
  weights: Float64Array,
  periods: Float64Array,
  durations: readonly number[],
): { power: Float64Array; duration: Float64Array; transitTime: Float64Array } {
  const oversample = 10;
  const shortest = Math.min(...durations);
  if (shortest < Number.EPSILON || Math.max(...durations) > periods[0])
    throw new Error(
      "BLS durations must be at least machine epsilon and not exceed any trial period.",
    );
  const binDuration = shortest / oversample;
  const maxBins = Math.ceil(periods[periods.length - 1] / binDuration) + oversample;
  if (maxBins > 100000)
    throw new Error(
      "BLS phase grid exceeds 100,000 bins per period. Reduce maximum period or increase the shortest transit duration.",
    );
  const sum = new Float64Array(maxBins + 1);
  const count = new Float64Array(maxBins + 1);
  const power = new Float64Array(periods.length);
  const duration = new Float64Array(periods.length);
  const transitTime = new Float64Array(periods.length);
  let total = 0;
  let weightSum = 0;
  for (let i = 0; i < time.length; i++) {
    total = fusedMultiplyAdd(centered[i], weights[i], total);
    weightSum += weights[i];
  }
  for (let trial = 0; trial < periods.length; trial++) {
    const period = periods[trial];
    const bins = Math.ceil(period / binDuration) + oversample;
    sum.fill(0, 0, bins + 1);
    count.fill(0, 0, bins + 1);
    for (let i = 0; i < time.length; i++) {
      const phase = fusedMultiplyAdd(-period, Math.floor(time[i] / period), time[i]);
      const bin = Math.trunc(phase / binDuration) + 1;
      sum[bin] = fusedMultiplyAdd(centered[i], weights[i], sum[bin]);
      count[bin] += weights[i];
    }
    // This reproduces run_bls's boundary convention, including the partial last bin.
    for (let n = 1, end = bins - oversample; n <= oversample; n++, end++) {
      sum[end] = sum[n];
      count[end] = count[n];
    }
    for (let n = 1; n <= bins; n++) {
      sum[n] += sum[n - 1];
      count[n] += count[n - 1];
    }
    let best = -Infinity;
    for (const requested of durations) {
      const width = Math.round(requested / binDuration);
      for (let start = 0; start <= bins - width; start++) {
        const insideSum = sum[start + width] - sum[start];
        const insideWeight = count[start + width] - count[start];
        const outsideSum = total - insideSum;
        const outsideWeight = weightSum - insideWeight;
        if (insideWeight < Number.EPSILON || outsideWeight < Number.EPSILON) continue;
        const insideMean = insideSum / insideWeight;
        const outsideMean = outsideSum / outsideWeight;
        const depth = outsideMean - insideMean;
        const score = 0.5 * insideWeight * depth * depth;
        if (outsideMean >= insideMean && score > best) {
          best = score;
          duration[trial] = width * binDuration;
          transitTime[trial] = fusedMultiplyAdd(start, binDuration, 0.5 * duration[trial]) % period;
        }
      }
    }
    power[trial] = best;
  }
  return { power, duration, transitTime };
}
