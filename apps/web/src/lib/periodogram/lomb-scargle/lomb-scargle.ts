/*! Floating-mean fast LS adapted from Astropy 8.0.3 (BSD-3-Clause); see LICENSE-ASTROPY.
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/fast_impl.py
 * Amplitude normalization follows Lightkurve 2.6.0 (MIT); see LICENSE-LIGHTKURVE.
 * https://github.com/lightkurve/lightkurve/blob/3d79898eff31b261189bd936d4fad8d2f2e4610a/src/lightkurve/periodogram.py
 */
import { lombScargleTrigSum } from "./lomb-scargle-nufft";

/** Lightkurve's equal-weight amplitude spectrum on ascending periods uniform in frequency. */
export function lombScargleAmplitude(
  time: Float64Array,
  flux: Float64Array,
  period: Float64Array,
): Float64Array {
  const count = period.length,
    n = time.length;
  // Reconstruct the ascending grid from its first two frequencies exactly as Astropy fast LS does.
  const f0 = 1 / period[count - 1],
    df = 1 / period[count - 2] - f0;
  const shifted = Float64Array.from(time, (value) => value - time[0]);
  const weights = new Float64Array(n).fill(1 / n);
  const mean = flux.reduce((sum, value) => sum + value / n, 0);
  const centered = Float64Array.from(flux, (value) => (value - mean) / n);
  const yh = lombScargleTrigSum(shifted, centered, f0, df, count);
  const w2 = lombScargleTrigSum(shifted, weights, f0 * 2, df * 2, count);
  const w1 = lombScargleTrigSum(shifted, weights, f0, df, count);
  const amplitude = new Float64Array(count);
  for (let k = 0; k < count; k++) {
    const S = w1.imaginary[k],
      C = w1.real[k],
      S2 = w2.imaginary[k],
      C2 = w2.real[k];
    const tangent = (S2 - 2 * S * C) / (C2 - (C * C - S * S));
    const denominator = Math.sqrt(1 + tangent * tangent);
    const S2w = tangent / denominator,
      C2w = 1 / denominator;
    const Cw = Math.sqrt(0.5) * Math.sqrt(1 + C2w);
    const Sw = Math.sqrt(0.5) * Math.sign(S2w) * Math.sqrt(1 - C2w);
    const YC = yh.real[k] * Cw + yh.imaginary[k] * Sw;
    const YS = yh.imaginary[k] * Cw - yh.real[k] * Sw;
    const CC = 0.5 * (1 + C2 * C2w + S2 * S2w) - (C * Cw + S * Sw) ** 2;
    const SS = 0.5 * (1 - C2 * C2w - S2 * S2w) - (S * Cw - C * Sw) ** 2;
    const psd = ((YC * YC) / CC + (YS * YS) / SS) * (0.5 * n);
    amplitude[count - 1 - k] = Math.sqrt(psd) * Math.sqrt(4 / n);
  }
  return amplitude;
}
