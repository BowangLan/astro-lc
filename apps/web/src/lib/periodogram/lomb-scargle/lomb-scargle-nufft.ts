/*! Low-rank NUFFT adapted from Astropy 8.0.3 (BSD-3-Clause); see LICENSE-ASTROPY.
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/utils.py
 * Astropy's algorithm follows Ruiz-Antolin & Townsend (2018), as implemented in FastTransforms.jl.
 */
import { inverseFourier } from "./lomb-scargle-fft";

function nextFastLength(n: number): number {
  let size = 2 ** Math.ceil(Math.log2(n));
  if (Math.floor(size / 16) * 9 > n) size = Math.floor(size / 16) * 9;
  else if (Math.floor(size / 128) * 81 > n) size = Math.floor(size / 128) * 81;
  else if (Math.floor(size / 4) * 3 > n) size = Math.floor(size / 4) * 3;
  else if (Math.floor(size / 32) * 27 > n) size = Math.floor(size / 32) * 27;
  return size;
}

function roundEven(value: number): number {
  const lower = Math.floor(value);
  return value - lower === 0.5 ? lower + (lower % 2 === 0 ? 0 : 1) : Math.round(value);
}

function chebyshev(x: number, count: number): Float64Array {
  const result = new Float64Array(count);
  result[0] = 1;
  if (count > 1) result[1] = x;
  for (let k = 1; k < count - 1; k++) result[k + 1] = 2 * x * result[k] - result[k - 1];
  return result;
}

function bessel(order: number, x: number, factorial: Float64Array): number {
  const m = Math.abs(order),
    half = 0.5 * x;
  let numerator = half ** m,
    result = 0;
  for (let k = 0; k < 8; k++) {
    result += numerator / (factorial[k] * factorial[m + k]);
    numerator *= -(half * half);
  }
  return order < 0 && m % 2 ? -result : result;
}

/** sum_j h[j] exp(2πi (f0 + k df) t[j]), with Astropy 8's default eps=5e-13. */
export function lombScargleTrigSum(
  time: Float64Array,
  h: Float64Array,
  f0: number,
  df: number,
  count: number,
): { real: Float64Array; imaginary: Float64Array } {
  const size = nextFastLength(Math.max(count, time.length));
  const indices = new Uint32Array(time.length),
    error = new Float64Array(time.length);
  const minimumTime = time.reduce((minimum, value) => Math.min(minimum, value), Infinity);
  let gamma = 0;
  for (let i = 0; i < time.length; i++) {
    const x = (time[i] - minimumTime) * df * size,
      nearest = roundEven(x);
    indices[i] = ((nearest % size) + size) % size;
    error[i] = ((x - nearest + 0.5) % 1) - 0.5;
    gamma = Math.max(gamma, Math.abs(error[i]));
  }
  // Smallest tabulated rank satisfying Astropy's default accuracy request.
  const rank = gamma <= 5e-13 ? 1 : 14;
  const factorial = new Float64Array(2 * rank + 8);
  factorial[0] = 1;
  for (let i = 1; i < factorial.length; i++) factorial[i] = factorial[i - 1] * i;
  const coefficientsReal = new Float64Array(rank * rank),
    coefficientsImaginary = new Float64Array(rank * rank);
  for (let p = 0; p < rank; p++) {
    for (let q = 0; q < rank; q++) {
      if ((q - p) % 2) continue;
      let value =
        4 *
        bessel((p + q) / 2, -gamma * Math.PI * 0.5, factorial) *
        bessel((q - p) / 2, -gamma * Math.PI * 0.5, factorial);
      if (p === 0) value *= 0.5;
      if (q === 0) value *= 0.5;
      const sign = q % 4 < 2 ? 1 : -1;
      if (q % 2) coefficientsImaginary[p * rank + q] = sign * value;
      else coefficientsReal[p * rank + q] = sign * value;
    }
  }
  const gridsReal = Array.from({ length: rank }, () => new Float64Array(size));
  const gridsImaginary = Array.from({ length: rank }, () => new Float64Array(size));
  for (let i = 0; i < time.length; i++) {
    const polynomial =
      gamma === 0 ? new Float64Array(rank).fill(1) : chebyshev(error[i] / gamma, rank);
    const phase = 2 * Math.PI * f0 * (time[i] - minimumTime);
    const hReal = h[i] * Math.cos(phase),
      hImaginary = h[i] * Math.sin(phase);
    const c = Math.cos(-Math.PI * error[i]),
      s = Math.sin(-Math.PI * error[i]);
    for (let q = 0; q < rank; q++) {
      let re = 0,
        im = 0;
      for (let p = 0; p < rank; p++) {
        re += polynomial[p] * coefficientsReal[p * rank + q];
        im += polynomial[p] * coefficientsImaginary[p * rank + q];
      }
      const uReal = c * re - s * im,
        uImaginary = c * im + s * re;
      // Scatter conjugate(U) * h into uniform bins before the inverse FFT.
      gridsReal[q][indices[i]] += uReal * hReal + uImaginary * hImaginary;
      gridsImaginary[q][indices[i]] += uReal * hImaginary - uImaginary * hReal;
    }
  }
  for (let q = 0; q < rank; q++) inverseFourier(gridsReal[q], gridsImaginary[q]);
  const real = new Float64Array(count),
    imaginary = new Float64Array(count);
  for (let k = 0; k < count; k++) {
    const polynomial = chebyshev((2 * k) / size - 1, rank);
    let re = 0,
      im = 0;
    for (let q = 0; q < rank; q++) {
      re += polynomial[q] * gridsReal[q][k];
      im += polynomial[q] * gridsImaginary[q][k];
    }
    const phase = 2 * Math.PI * minimumTime * (f0 + df * k);
    real[k] = re * Math.cos(phase) - im * Math.sin(phase);
    imaginary[k] = re * Math.sin(phase) + im * Math.cos(phase);
  }
  return { real, imaginary };
}
