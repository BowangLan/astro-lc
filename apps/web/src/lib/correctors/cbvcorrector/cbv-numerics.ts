/*! Numerical routines for the Cotrending Basis Vectors (CBV) corrector, adapted from Lightkurve,
 * SciPy, Astropy, and scikit-learn.
 * Lightkurve Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * CBVCorrector & CotrendingBasisVectors:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
 * Over-fitting and under-fitting goodness metrics:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/metrics.py
 * Gaussian prior regression, sigma clipping, and uncertainty propagation:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * Periodogram default grid and amplitude normalization:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/periodogram.py
 * NumPy's dense solve dispatch (the imported LAPACK port retains its BSD license):
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/linalg/_linalg.py
 */
import { CholeskyDecomposition, Matrix, SingularValueDecomposition } from "ml-matrix";
import { multiplyDenseColumnMajor } from "../../numerics/blas/blas-dense-column-major";
import { multiplyDenseRowMajor } from "../../numerics/blas/blas-dense-row-major";
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";
import { solveDenseLinearSystem } from "../../numerics/lapack/lapack-linear-solve";
import type { CbvSet } from "./cbv-types";

export function median(values: ArrayLike<number>): number {
  const sorted: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isFinite(v)) sorted.push(v);
  }
  if (sorted.length === 0) return NaN;
  sorted.sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function populationStd(values: ArrayLike<number>): number {
  let mean = 0;
  let square = 0;
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!Number.isFinite(value)) continue;
    const delta = value - mean;
    mean += delta / ++count;
    square += delta * (value - mean);
  }
  if (count === 0) return NaN;
  return Math.sqrt(square / count);
}

function quantile(sorted: readonly number[], probability: number): number {
  const position = (sorted.length - 1) * probability;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

/** Mulberry32 deterministic PRNG when seed is provided, or Math.random otherwise. */
export function createPrng(seed?: number): () => number {
  if (seed === undefined) return Math.random;
  let state = seed | 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function createNormalRng(rng: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const value = spare;
      spare = null;
      return value;
    }
    const u1 = Math.max(Number.MIN_VALUE, rng());
    const u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
}

/** Astropy sigma_clip defaults: median center, population standard deviation, maxiters=5. */
export function sigmaClip(
  residuals: Float64Array,
  mask: readonly boolean[],
  sigma: number,
): boolean[] {
  const clipped = mask.map((selected) => !selected);
  for (let iteration = 0; iteration < 5; iteration++) {
    const sample: number[] = [];
    for (let row = 0; row < residuals.length; row++) {
      if (!clipped[row] && Number.isFinite(residuals[row])) sample.push(residuals[row]);
    }
    if (sample.length === 0) break;
    const center = median(sample);
    const limit = sigma * populationStd(sample);
    let changed = false;
    for (let row = 0; row < residuals.length; row++) {
      if (clipped[row]) continue;
      const value = residuals[row];
      if (!Number.isFinite(value) || value < center - limit || value > center + limit) {
        clipped[row] = true;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return clipped;
}

/**
 * Align a CbvSet to target cadence numbers, matching CotrendingBasisVectors.align().
 * Cadence numbers missing from cbvSet receive NaN vector values and gapIndicators = true.
 */
export function alignCbvSet(
  cbvSet: CbvSet,
  targetCadenceno: Int32Array | Float64Array,
  warn?: (message: string) => void,
): CbvSet {
  const poorlyAlignedThreshold = 0.5;
  const cbvIndexByCadence = new Map<number, number>();
  for (let j = 0; j < cbvSet.cadenceno.length; j++) {
    const cadence = cbvSet.cadenceno[j];
    if (Number.isFinite(cadence) && !cbvIndexByCadence.has(cadence)) {
      cbvIndexByCadence.set(cadence, j);
    }
  }

  const targetLen = targetCadenceno.length;
  const alignedTime = new Float64Array(targetLen);
  const alignedCadenceno = Float64Array.from(targetCadenceno);
  const alignedGaps = new Array<boolean>(targetLen);
  const vectorKeys = Object.keys(cbvSet.vectors)
    .map(Number)
    .filter((k) => Number.isInteger(k) && k >= 1)
    .sort((a, b) => a - b);

  const alignedVectors: Record<number, Float64Array> = {};
  for (const key of vectorKeys) {
    alignedVectors[key] = new Float64Array(targetLen);
  }

  let missingCount = 0;
  let matchedCount = 0;
  for (let i = 0; i < targetLen; i++) {
    const cadence = targetCadenceno[i];
    const sourceIdx = cbvIndexByCadence.get(cadence);
    if (sourceIdx === undefined) {
      missingCount++;
      alignedTime[i] = NaN;
      alignedGaps[i] = true;
      for (const key of vectorKeys) alignedVectors[key][i] = NaN;
    } else {
      matchedCount++;
      alignedTime[i] = cbvSet.time[sourceIdx];
      alignedGaps[i] = cbvSet.gapIndicators ? Boolean(cbvSet.gapIndicators[sourceIdx]) : false;
      for (const key of vectorKeys) alignedVectors[key][i] = cbvSet.vectors[key][sourceIdx];
    }
  }

  const poorlyAligned =
    (targetLen > 0 && missingCount / targetLen > poorlyAlignedThreshold) ||
    (cbvSet.cadenceno.length > 0 &&
      matchedCount / cbvSet.cadenceno.length < poorlyAlignedThreshold);

  if (poorlyAligned) {
    warn?.(
      `The ${cbvSet.cbvType} CBVs do not appear to be well aligned to the light curve. Consider using interpolate_cbvs=true.`,
    );
  }

  return {
    cbvType: cbvSet.cbvType,
    band: cbvSet.band,
    time: alignedTime,
    cadenceno: alignedCadenceno,
    gapIndicators: alignedGaps,
    vectors: alignedVectors,
  };
}

function pchipEdgeSlope(h0: number, h1: number, m0: number, m1: number): number {
  let d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
  if (Math.sign(d) !== Math.sign(m0)) {
    d = 0;
  } else if (Math.sign(m0) !== Math.sign(m1) && Math.abs(d) > 3 * Math.abs(m0)) {
    d = 3 * m0;
  }
  return d;
}

/**
 * Piecewise Cubic Hermite Interpolating Polynomial (Fritsch-Butland / Moler / SciPy PchipInterpolator).
 * When extrapolate is false, points outside [x[0], x[n - 1]] are filled with NaN.
 */
export function pchipInterpolate(
  x: Float64Array,
  y: Float64Array,
  xNew: Float64Array,
  extrapolate = false,
): Float64Array {
  const n = x.length;
  if (n !== y.length) throw new Error("pchipInterpolate requires x and y to have equal length.");
  if (n < 2) throw new Error("pchipInterpolate requires at least 2 finite sample points.");

  const hk = new Float64Array(n - 1);
  const mk = new Float64Array(n - 1);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) {
      throw new Error("pchipInterpolate requires finite x and y values.");
    }
  }
  for (let i = 0; i < n - 1; i++) {
    const h = x[i + 1] - x[i];
    if (!(h > 0)) {
      throw new Error("pchipInterpolate requires strictly increasing x values.");
    }
    hk[i] = h;
    mk[i] = (y[i + 1] - y[i]) / h;
  }

  const dk = new Float64Array(n);
  if (n === 2) {
    dk[0] = mk[0];
    dk[1] = mk[0];
  } else {
    for (let k = 1; k < n - 1; k++) {
      const mPrev = mk[k - 1];
      const mCurr = mk[k];
      if (mPrev === 0 || mCurr === 0 || Math.sign(mPrev) !== Math.sign(mCurr)) {
        dk[k] = 0;
      } else {
        const w1 = 2 * hk[k] + hk[k - 1];
        const w2 = hk[k] + 2 * hk[k - 1];
        dk[k] = (w1 + w2) / (w1 / mPrev + w2 / mCurr);
      }
    }
    dk[0] = pchipEdgeSlope(hk[0], hk[1], mk[0], mk[1]);
    dk[n - 1] = pchipEdgeSlope(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
  }

  // Cubic Hermite polynomial coefficients per interval: c0*s^3 + c1*s^2 + c2*s + c3
  const c0 = new Float64Array(n - 1);
  const c1 = new Float64Array(n - 1);
  const c2 = new Float64Array(n - 1);
  const c3 = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const h = hk[i];
    const t = (dk[i] + dk[i + 1] - 2 * mk[i]) / h;
    c0[i] = t / h;
    c1[i] = (mk[i] - dk[i]) / h - t;
    c2[i] = dk[i];
    c3[i] = y[i];
  }

  const xMin = x[0];
  const xMax = x[n - 1];
  const out = new Float64Array(xNew.length);
  for (let m = 0; m < xNew.length; m++) {
    const xi = xNew[m];
    if (!Number.isFinite(xi)) {
      out[m] = NaN;
      continue;
    }
    if (!extrapolate && (xi < xMin || xi > xMax)) {
      out[m] = NaN;
      continue;
    }

    let idx: number;
    if (xi <= xMin) {
      idx = 0;
    } else if (xi >= xMax) {
      idx = n - 2;
    } else {
      let lo = 0;
      let hi = n - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >>> 1;
        if (x[mid] <= xi) lo = mid;
        else hi = mid;
      }
      idx = lo;
    }

    const s = xi - x[idx];
    out[m] = ((c0[idx] * s + c1[idx]) * s + c2[idx]) * s + c3[idx];
  }
  return out;
}

/**
 * Filter out gapped/NaN cadences in cbvSet and PCHIP-interpolate each vector onto targetTime,
 * matching CotrendingBasisVectors.interpolate().
 * When extrapolate is false, out-of-range interpolated values are filled with 0.0 (with warning).
 */
export function interpolateCbvSet(
  cbvSet: CbvSet,
  targetTime: Float64Array,
  extrapolate = false,
  targetCadenceno?: Int32Array | Float64Array | null,
  warn?: (message: string) => void,
): CbvSet {
  const vectorKeys = Object.keys(cbvSet.vectors)
    .map(Number)
    .filter((k) => Number.isInteger(k) && k >= 1)
    .sort((a, b) => a - b);

  let targetMin = Infinity;
  let targetMax = -Infinity;
  for (let i = 0; i < targetTime.length; i++) {
    const t = targetTime[i];
    if (Number.isFinite(t)) {
      if (t < targetMin) targetMin = t;
      if (t > targetMax) targetMax = t;
    }
  }

  let extrapWarned = false;
  let zeroFillWarned = false;
  const interpolatedVectors: Record<number, Float64Array> = {};

  for (const key of vectorKeys) {
    const sourceVec = cbvSet.vectors[key];
    const pairs: { t: number; v: number }[] = [];
    for (let i = 0; i < cbvSet.time.length; i++) {
      if (cbvSet.gapIndicators?.[i]) continue;
      const t = cbvSet.time[i];
      const v = sourceVec[i];
      if (Number.isFinite(t) && Number.isFinite(v)) {
        pairs.push({ t, v });
      }
    }
    pairs.sort((a, b) => a.t - b.t);

    // Deduplicate equal timestamps while preserving strictly increasing x for PCHIP
    const dedupT: number[] = [];
    const dedupV: number[] = [];
    for (let i = 0; i < pairs.length; i++) {
      if (dedupT.length > 0 && pairs[i].t === dedupT[dedupT.length - 1]) continue;
      dedupT.push(pairs[i].t);
      dedupV.push(pairs[i].v);
    }

    if (dedupT.length < 2) {
      throw new Error(
        `CBV interpolation requires at least 2 finite non-gapped cadences in VECTOR_${key}.`,
      );
    }

    if (
      !extrapolate &&
      !extrapWarned &&
      Number.isFinite(targetMin) &&
      (targetMin < dedupT[0] || targetMax > dedupT[dedupT.length - 1])
    ) {
      warn?.(
        "Extrapolation of CBVs appears to be necessary. Extrapolated values will be filled with zeros. Recommend setting extrapolate_cbvs=true.",
      );
      extrapWarned = true;
    }

    const interp = pchipInterpolate(
      Float64Array.from(dedupT),
      Float64Array.from(dedupV),
      targetTime,
      extrapolate,
    );

    let hadNaN = false;
    for (let i = 0; i < interp.length; i++) {
      if (Number.isNaN(interp[i])) {
        interp[i] = 0;
        hadNaN = true;
      }
    }
    if (hadNaN && !zeroFillWarned) {
      warn?.("Some interpolated (or extrapolated) CBV values have been set to zero.");
      zeroFillWarned = true;
    }

    interpolatedVectors[key] = interp;
  }

  return {
    cbvType: cbvSet.cbvType,
    band: cbvSet.band,
    time: Float64Array.from(targetTime),
    cadenceno: targetCadenceno
      ? Float64Array.from(targetCadenceno)
      : Float64Array.from({ length: targetTime.length }, (_, i) => i),
    gapIndicators: new Array<boolean>(targetTime.length).fill(false),
    vectors: interpolatedVectors,
  };
}

function bitCeil(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** In-place radix-2 Cooley-Tukey FFT. When inverse=true, computes sum_m x[m] exp(+2pi i m k / N). */
function fftRadix2(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >>> 1;
    while ((j & bit) !== 0) {
      j ^= bit;
      bit >>>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tmpRe = re[i];
      re[i] = re[j];
      re[j] = tmpRe;
      const tmpIm = im[i];
      im[i] = im[j];
      im[j] = tmpIm;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >>> 1;
    const angle = (sign * 2 * Math.PI) / size;
    const wStepRe = Math.cos(angle);
    const wStepIm = Math.sin(angle);
    for (let start = 0; start < n; start += size) {
      let wRe = 1;
      let wIm = 0;
      for (let k = 0; k < half; k++) {
        const idx1 = start + k;
        const idx2 = idx1 + half;
        const vRe = re[idx2] * wRe - im[idx2] * wIm;
        const vIm = re[idx2] * wIm + im[idx2] * wRe;
        re[idx2] = re[idx1] - vRe;
        im[idx2] = im[idx1] - vIm;
        re[idx1] += vRe;
        im[idx1] += vIm;
        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }
}

/** Press & Rybicki Lagrange extirpolation onto an integer grid of length Nfft (M = 4). */
function extirpolateComplex(
  x: Float64Array,
  yRe: Float64Array,
  yIm: Float64Array,
  nfft: number,
): { re: Float64Array; im: Float64Array } {
  const M = 4;
  const outRe = new Float64Array(nfft);
  const outIm = new Float64Array(nfft);
  const maxIlo = nfft - M;

  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    const floored = Math.floor(xi);
    if (xi === floored) {
      const idx = ((floored % nfft) + nfft) % nfft;
      outRe[idx] += yRe[i];
      outIm[idx] += yIm[i];
      continue;
    }
    let ilo = Math.trunc(xi - 2);
    if (ilo < 0) ilo = 0;
    else if (ilo > maxIlo) ilo = maxIlo;

    const d0 = xi - ilo;
    const d1 = xi - (ilo + 1);
    const d2 = xi - (ilo + 2);
    const d3 = xi - (ilo + 3);
    const prod = d0 * d1 * d2 * d3;
    const numRe = yRe[i] * prod;
    const numIm = yIm[i] * prod;

    // Denominators for j = 0..3 matching M=4 factorial recursion: 6, -2, 2, -6
    // Corresponding indices ilo + (3 - j): ilo+3, ilo+2, ilo+1, ilo+0
    const f3 = 1 / (6 * d3);
    const f2 = 1 / (-2 * d2);
    const f1 = 1 / (2 * d1);
    const f0 = 1 / (-6 * d0);

    outRe[ilo + 3] += numRe * f3;
    outIm[ilo + 3] += numIm * f3;
    outRe[ilo + 2] += numRe * f2;
    outIm[ilo + 2] += numIm * f2;
    outRe[ilo + 1] += numRe * f1;
    outIm[ilo + 1] += numIm * f1;
    outRe[ilo] += numRe * f0;
    outIm[ilo] += numIm * f0;
  }

  return { re: outRe, im: outIm };
}

function trigSumFasper(
  tShifted: Float64Array,
  h: Float64Array,
  f0: number,
  df: number,
  nf: number,
  freqFactor: number,
): { s: Float64Array; c: Float64Array } {
  const f0Scaled = f0 * freqFactor;
  const dfScaled = df * freqFactor;
  const oversampling = 8;
  const nfft = bitCeil(Math.max(16, Math.ceil(nf * oversampling)));

  const n = tShifted.length;
  const hRe = new Float64Array(n);
  const hIm = new Float64Array(n);
  const tnorm = new Float64Array(n);
  const scale = nfft * dfScaled;

  if (f0Scaled > 0) {
    const twoPiF0 = 2 * Math.PI * f0Scaled;
    for (let i = 0; i < n; i++) {
      const ti = tShifted[i];
      const phi = twoPiF0 * ti;
      hRe[i] = h[i] * Math.cos(phi);
      hIm[i] = h[i] * Math.sin(phi);
      let tn = (ti * scale) % nfft;
      if (tn < 0) tn += nfft;
      tnorm[i] = tn;
    }
  } else {
    for (let i = 0; i < n; i++) {
      hRe[i] = h[i];
      let tn = (tShifted[i] * scale) % nfft;
      if (tn < 0) tn += nfft;
      tnorm[i] = tn;
    }
  }

  const grid = extirpolateComplex(tnorm, hRe, hIm, nfft);
  fftRadix2(grid.re, grid.im, true);
  return {
    c: grid.re.subarray(0, nf),
    s: grid.im.subarray(0, nf),
  };
}

function detectRegularFrequencyGrid(
  frequencies: Float64Array,
): { f0: number; df: number; nf: number } | null {
  const nf = frequencies.length;
  if (nf < 2) return null;
  const f0 = frequencies[0];
  const df = frequencies[1] - f0;
  if (!(f0 >= 0) || !(df > 0)) return null;
  const eps = 1e-6 * df;
  for (let i = 2; i < nf; i++) {
    const step = frequencies[i] - frequencies[i - 1];
    if (Math.abs(step - df) > eps) return null;
  }
  return { f0, df, nf };
}

/**
 * Default Lomb-Scargle frequency grid matching Lightkurve's lc.to_periodogram():
 * evenly spaced from 1 / (baseline * oversampleFactor) up to nyquist * nyquistFactor.
 */
export function defaultLombScargleFrequencies(
  time: Float64Array,
  oversampleFactor = 5,
  nyquistFactor = 1,
): Float64Array {
  const finite: number[] = [];
  for (let i = 0; i < time.length; i++) {
    if (Number.isFinite(time[i])) finite.push(time[i]);
  }
  if (finite.length < 3) return new Float64Array(0);
  finite.sort((a, b) => a - b);

  const baseline = finite[finite.length - 1] - finite[0];
  if (!(baseline > 0)) return new Float64Array(0);

  const diffs = new Float64Array(finite.length - 1);
  for (let i = 0; i < finite.length - 1; i++) diffs[i] = finite[i + 1] - finite[i];
  const dt = median(diffs);
  if (!(dt > 0)) return new Float64Array(0);

  const nyquist = (0.5 / dt) * nyquistFactor;
  const fs = 1 / (baseline * oversampleFactor);
  if (!(fs > 0) || !(nyquist > fs)) return new Float64Array(0);

  const count = Math.ceil((nyquist - fs) / fs);
  if (count <= 0) return new Float64Array(0);

  const freqs = new Float64Array(count);
  for (let i = 0; i < count; i++) freqs[i] = fs + i * fs;
  return freqs;
}

/**
 * Floating-mean Lomb-Scargle periodogram (Zechmeister & Kurster 2009 / Astropy LombScargle).
 * Default normalization "amplitude" matches lightkurve's lc.to_periodogram() used in
 * overfit_metric_lombscargle(). Uses O(N log N) Press & Rybicki FFT extirpolation for large
 * regular frequency grids and exact direct evaluation otherwise.
 */
export function lombScarglePower(
  time: Float64Array,
  flux: Float64Array,
  frequencies: Float64Array,
  normalization: "amplitude" | "psd" | "standard" = "amplitude",
): Float64Array {
  const n = time.length;
  const nf = frequencies.length;
  const power = new Float64Array(nf);
  if (n < 2 || nf === 0) return power;

  let tMin = Infinity;
  let yMean = 0;
  for (let i = 0; i < n; i++) {
    if (time[i] < tMin) tMin = time[i];
    yMean += flux[i];
  }
  yMean /= n;

  const tShifted = new Float64Array(n);
  const yCentered = new Float64Array(n);
  let yy = 0;
  for (let i = 0; i < n; i++) {
    tShifted[i] = time[i] - tMin;
    const yc = flux[i] - yMean;
    yCentered[i] = yc;
    yy += yc * yc;
  }
  yy /= n;

  if (yy === 0) return power;

  const regular = n >= 64 && nf >= 64 ? detectRegularFrequencyGrid(frequencies) : null;
  if (regular) {
    const w = new Float64Array(n).fill(1 / n);
    const wy = new Float64Array(n);
    for (let i = 0; i < n; i++) wy[i] = yCentered[i] / n;

    const yh = trigSumFasper(tShifted, wy, regular.f0, regular.df, nf, 1);
    const w2 = trigSumFasper(tShifted, w, regular.f0, regular.df, nf, 2);
    const w1 = trigSumFasper(tShifted, w, regular.f0, regular.df, nf, 1);

    for (let k = 0; k < nf; k++) {
      const ck = w1.c[k];
      const sk = w1.s[k];
      const c2k = w2.c[k];
      const s2k = w2.s[k];
      const num = s2k - 2 * sk * ck;
      const den = c2k - (ck * ck - sk * sk);
      const hyp = Math.hypot(num, den);

      let s2w: number;
      let c2w: number;
      if (hyp === 0) {
        s2w = 0;
        c2w = 1;
      } else if (den < 0) {
        s2w = -num / hyp;
        c2w = -den / hyp;
      } else {
        s2w = num / hyp;
        c2w = den / hyp;
      }

      const cw = Math.sqrt(0.5 * (1 + c2w));
      const sw = Math.sqrt(0.5 * Math.max(0, 1 - c2w)) * (s2w < 0 ? -1 : s2w > 0 ? 1 : 0);

      const yc = yh.c[k] * cw + yh.s[k] * sw;
      const ys = yh.s[k] * cw - yh.c[k] * sw;
      const cTau = ck * cw + sk * sw;
      const sTau = sk * cw - ck * sw;
      const cc = 0.5 * (1 + c2k * c2w + s2k * s2w) - cTau * cTau;
      const ss = 0.5 * (1 - c2k * c2w - s2k * s2w) - sTau * sTau;

      const pRaw = Math.max(
        0,
        (cc > 1e-15 ? (yc * yc) / cc : 0) + (ss > 1e-15 ? (ys * ys) / ss : 0),
      );
      if (normalization === "amplitude") {
        power[k] = Math.sqrt(2 * pRaw);
      } else if (normalization === "psd") {
        power[k] = 0.5 * n * pRaw;
      } else {
        power[k] = pRaw / yy;
      }
    }
    return power;
  }

  // Exact direct floating-mean Lomb-Scargle evaluation
  const invN = 1 / n;
  for (let k = 0; k < nf; k++) {
    const omega = 2 * Math.PI * frequencies[k];
    let s = 0;
    let c = 0;
    let s2 = 0;
    let c2 = 0;
    for (let i = 0; i < n; i++) {
      const wt = omega * tShifted[i];
      const si = Math.sin(wt);
      const ci = Math.cos(wt);
      s += si;
      c += ci;
      s2 += 2 * si * ci;
      c2 += 1 - 2 * si * si;
    }
    s *= invN;
    c *= invN;
    s2 = s2 * invN - 2 * s * c;
    c2 = c2 * invN - (c * c - s * s);
    const omegaTau = 0.5 * Math.atan2(s2, c2);

    let ycTau = 0;
    let ysTau = 0;
    let ccTau = 0;
    let ssTau = 0;
    let cTau = 0;
    let sTau = 0;
    for (let i = 0; i < n; i++) {
      const phase = omega * tShifted[i] - omegaTau;
      const si = Math.sin(phase);
      const ci = Math.cos(phase);
      const yi = yCentered[i];
      ycTau += yi * ci;
      ysTau += yi * si;
      ccTau += ci * ci;
      ssTau += si * si;
      cTau += ci;
      sTau += si;
    }
    ycTau *= invN;
    ysTau *= invN;
    cTau *= invN;
    sTau *= invN;
    ccTau = ccTau * invN - cTau * cTau;
    ssTau = ssTau * invN - sTau * sTau;

    const pRaw = Math.max(
      0,
      (ccTau > 1e-15 ? (ycTau * ycTau) / ccTau : 0) + (ssTau > 1e-15 ? (ysTau * ysTau) / ssTau : 0),
    );
    if (normalization === "amplitude") {
      power[k] = Math.sqrt(2 * pRaw);
    } else if (normalization === "psd") {
      power[k] = 0.5 * n * pRaw;
    } else {
      power[k] = pRaw / yy;
    }
  }
  return power;
}

function sigmoidInv(x: number): number {
  return 2 / (1 + Math.exp(x));
}

/**
 * Faithful port of lightkurve.correctors.metrics.overfit_metric_lombscargle().
 * Returns a score in [0, 1] where 0 => severe over-fitting and 1 => no over-fitting.
 */
export function overfitMetricLombScargle(
  origTime: Float64Array,
  origFlux: Float64Array,
  corrFlux: Float64Array,
  corrFluxErr: Float64Array,
  nSamples = 10,
  rng: () => number = Math.random,
): number {
  const origT: number[] = [];
  const origF: number[] = [];
  const corrT: number[] = [];
  const corrF: number[] = [];
  const corrE: number[] = [];

  for (let i = 0; i < origTime.length; i++) {
    const t = origTime[i];
    if (!Number.isFinite(t)) continue;
    const f0 = origFlux[i];
    if (Number.isFinite(f0)) {
      origT.push(t);
      origF.push(f0);
    }
    const f1 = corrFlux[i];
    if (Number.isFinite(f1)) {
      corrT.push(t);
      corrF.push(f1);
      corrE.push(Number.isFinite(corrFluxErr[i]) ? corrFluxErr[i] : NaN);
    }
  }

  if (corrF.length < 3 || origF.length < 3) return 1;

  const origMed = median(origF);
  const corrMed = median(corrF);
  const origScale = origMed !== 0 && Number.isFinite(origMed) ? origMed : 1;
  const corrScale = corrMed !== 0 && Number.isFinite(corrMed) ? corrMed : 1;

  const origTimeArr = Float64Array.from(origT);
  const origFluxNorm = Float64Array.from(origF, (v) =>
    origMed !== 0 && Number.isFinite(origMed) ? v / origScale - 1 : v - origMed,
  );
  const corrTimeArr = Float64Array.from(corrT);
  const corrFluxNorm = Float64Array.from(corrF, (v) =>
    corrMed !== 0 && Number.isFinite(corrMed) ? v / corrScale - 1 : v - corrMed,
  );

  let errSum = 0;
  let errCount = 0;
  const absCorrScale = Math.abs(corrScale);
  for (let i = 0; i < corrE.length; i++) {
    if (Number.isFinite(corrE[i])) {
      errSum += corrE[i] / absCorrScale;
      errCount++;
    }
  }
  const meanCorrectedUncertainties = errCount > 0 ? errSum / errCount : 0;

  const frequencies = defaultLombScargleFrequencies(origTimeArr, 5, 1);
  if (frequencies.length === 0) return 1;

  const pgOrig = lombScarglePower(origTimeArr, origFluxNorm, frequencies, "amplitude");
  const pgCorrected = lombScarglePower(corrTimeArr, corrFluxNorm, frequencies, "amplitude");

  let positiveSum = 0;
  let positiveCount = 0;
  for (let k = 0; k < frequencies.length; k++) {
    const change = pgCorrected[k] - pgOrig[k];
    if (Number.isFinite(change) && change > 0) {
      positiveSum += change;
      positiveCount++;
    }
  }

  if (positiveCount === 0) return sigmoidInv(0);

  const samples = Math.max(1, Math.floor(nSamples));
  const normal = createNormalRng(rng);
  const wgn = new Float64Array(origTimeArr.length);
  let metricSum = 0;

  for (let s = 0; s < samples; s++) {
    for (let i = 0; i < wgn.length; i++) {
      wgn[i] = normal() * meanCorrectedUncertainties;
    }
    const pgNoise = lombScarglePower(origTimeArr, wgn, frequencies, "amplitude");
    let noisePowerSum = 0;
    let noisePowerCount = 0;
    for (let k = 0; k < pgNoise.length; k++) {
      if (Number.isFinite(pgNoise[k])) {
        noisePowerSum += pgNoise[k];
        noisePowerCount++;
      }
    }
    const meanNoisePower = noisePowerCount > 0 ? noisePowerSum / noisePowerCount : 0;
    const denominator = positiveCount * meanNoisePower;
    if (denominator === 0) {
      metricSum = Infinity;
      break;
    }
    metricSum += positiveSum / denominator;
  }

  const metric = metricSum / samples;
  return sigmoidInv(Math.max(metric, 0));
}

/**
 * Faithful port of lightkurve.correctors.metrics.underfit_metric_neighbors().
 * Measures mean cubed absolute Pearson correlation between corrFlux and neighborFluxes.
 * Returns a score in [0, 1] where 0 => strong residual correlation (under-fitting) and 1 => WGN-like.
 */
export function underfitMetricNeighbors(
  corrFlux: Float64Array,
  neighborFluxes: readonly Float64Array[],
): number {
  const nNeighbors = neighborFluxes.length;
  if (nNeighbors === 0) {
    throw new Error("underfitMetricNeighbors requires at least one neighboring target flux array.");
  }
  const nTotal = corrFlux.length;
  for (let j = 0; j < nNeighbors; j++) {
    if (neighborFluxes[j].length !== nTotal) {
      throw new Error("Neighboring target flux arrays must have the same length as corrFlux.");
    }
  }

  // Median-center each flux series (invariant under positive scaling after RMS normalization)
  const targetMed = median(corrFlux);
  const neighborMeds = neighborFluxes.map((arr) => median(arr));

  // Keep only cadences where target and all neighbors are finite
  const validRows: number[] = [];
  for (let i = 0; i < nTotal; i++) {
    if (!Number.isFinite(corrFlux[i])) continue;
    let allFinite = true;
    for (let j = 0; j < nNeighbors; j++) {
      if (!Number.isFinite(neighborFluxes[j][i])) {
        allFinite = false;
        break;
      }
    }
    if (allFinite) validRows.push(i);
  }

  const nCadences = validRows.length;
  if (nCadences < 2) return 1;

  // Build RMS-normalized target vector
  const targetUnit = new Float64Array(nCadences);
  let targetSqSum = 0;
  for (let r = 0; r < nCadences; r++) {
    const centered = corrFlux[validRows[r]] - targetMed;
    targetUnit[r] = centered;
    targetSqSum += centered * centered;
  }
  const targetRms = Math.sqrt(targetSqSum / nCadences);
  if (targetRms > 0) {
    for (let r = 0; r < nCadences; r++) targetUnit[r] /= targetRms;
  } else {
    targetUnit.fill(0);
  }

  // Compute target-neighbor Pearson correlations (last column of _compute_correlation)
  let absCubedSum = 0;
  let finiteCorrCount = 0;
  for (let j = 0; j < nNeighbors; j++) {
    const neighbor = neighborFluxes[j];
    const med = neighborMeds[j];
    let sqSum = 0;
    let dot = 0;
    for (let r = 0; r < nCadences; r++) {
      const centered = neighbor[validRows[r]] - med;
      sqSum += centered * centered;
      dot += centered * targetUnit[r];
    }
    const rms = Math.sqrt(sqSum / nCadences);
    const corr = rms > 0 ? dot / (rms * nCadences) : 0;
    if (Number.isFinite(corr)) {
      const absCorr = Math.abs(corr);
      absCubedSum += absCorr * absCorr * absCorr;
      finiteCorrCount++;
    }
  }

  // Upstream constants from metrics.py (beta, badLimit = 0.95)
  const beta0 = 0.0007;
  const beta1 = 0.8083;
  const beta2 = -0.5023;
  const wgnCorrelation = beta0 + beta1 * Math.pow(nCadences, beta2);
  const badLimit = 0.95;
  const correlationScale = (1 / wgnCorrelation) * Math.log(2 / badLimit - 1);

  // Include the zeroed diagonal element (self-correlation = 0) in the column mean to match metrics.py
  const meanAbsCubed = absCubedSum / (finiteCorrCount + 1);
  const correlation = correlationScale * meanAbsCubed;
  return sigmoidInv(correlation);
}

export interface BrentMinimizeResult {
  x: number;
  fun: number;
  nfev: number;
  converged: boolean;
}

/**
 * Faithful port of scipy.optimize.minimize_scalar(..., method="Bounded") (_minimize_scalar_bounded).
 */
export function brentMinimizeBounded(
  fn: (x: number) => number,
  lower: number,
  upper: number,
  maxIter = 100,
  xatol = 1e-5,
): BrentMinimizeResult {
  if (!Number.isFinite(lower) || !Number.isFinite(upper)) {
    throw new Error("Optimization bounds must be finite scalars.");
  }
  if (lower > upper) {
    throw new Error("The lower bound exceeds the upper bound.");
  }
  if (lower === upper) {
    const fun = fn(lower);
    return { x: lower, fun, nfev: 1, converged: Number.isFinite(fun) };
  }

  const maxfun = Math.max(1, Math.floor(maxIter));
  const sqrtEps = Math.sqrt(2.2e-16);
  const goldenMean = 0.5 * (3 - Math.sqrt(5));

  let a = lower;
  let b = upper;
  let fulc = a + goldenMean * (b - a);
  let nfc = fulc;
  let xf = fulc;
  let rat = 0;
  let e = 0;
  let x = xf;
  let fx = fn(x);
  let num = 1;
  let fu = Infinity;

  let ffulc = fx;
  let fnfc = fx;
  let xm = 0.5 * (a + b);
  let tol1 = sqrtEps * Math.abs(xf) + xatol / 3;
  let tol2 = 2 * tol1;
  let converged = true;

  while (Math.abs(xf - xm) > tol2 - 0.5 * (b - a)) {
    let golden = true;
    if (Math.abs(e) > tol1) {
      golden = false;
      let r = (xf - nfc) * (fx - ffulc);
      let q = (xf - fulc) * (fx - fnfc);
      let p = (xf - fulc) * q - (xf - nfc) * r;
      q = 2 * (q - r);
      if (q > 0) p = -p;
      q = Math.abs(q);
      r = e;
      e = rat;

      if (Math.abs(p) < Math.abs(0.5 * q * r) && p > q * (a - xf) && p < q * (b - xf)) {
        rat = p / q;
        x = xf + rat;
        if (x - a < tol2 || b - x < tol2) {
          const si = xm - xf >= 0 ? 1 : -1;
          rat = tol1 * si;
        }
      } else {
        golden = true;
      }
    }

    if (golden) {
      e = xf >= xm ? a - xf : b - xf;
      rat = goldenMean * e;
    }

    const si = rat >= 0 ? 1 : -1;
    x = xf + si * Math.max(Math.abs(rat), tol1);
    fu = fn(x);
    num++;

    if (fu <= fx) {
      if (x >= xf) a = xf;
      else b = xf;
      fulc = nfc;
      ffulc = fnfc;
      nfc = xf;
      fnfc = fx;
      xf = x;
      fx = fu;
    } else {
      if (x < xf) a = x;
      else b = x;
      if (fu <= fnfc || nfc === xf) {
        fulc = nfc;
        ffulc = fnfc;
        nfc = x;
        fnfc = fu;
      } else if (fu <= ffulc || fulc === xf || fulc === nfc) {
        fulc = x;
        ffulc = fu;
      }
    }

    xm = 0.5 * (a + b);
    tol1 = sqrtEps * Math.abs(xf) + xatol / 3;
    tol2 = 2 * tol1;

    if (num >= maxfun) {
      converged = false;
      break;
    }
  }

  if (Number.isNaN(xf) || Number.isNaN(fx) || Number.isNaN(fu)) {
    converged = false;
  }

  return { x: xf, fun: fx, nfev: num, converged };
}

export function multiplyDesignColumns(
  columns: readonly Float64Array[],
  coefficients: ArrayLike<number>,
  rows: number,
  validRows?: readonly boolean[],
): Float64Array {
  // DesignMatrixCollection.X is C contiguous. Its native dot uses the dense
  // row-major GEMV reduction, including contracted multiply-add operations.
  const model = multiplyDenseRowMajor(columns, coefficients, rows);
  if (validRows) {
    for (let row = 0; row < rows; row++) {
      if (!validRows[row]) model[row] = NaN;
    }
  }
  return model;
}

function solveNormalEquations(
  precision: Matrix,
  target: Matrix,
): {
  coefficients: Float64Array;
  covariance: Matrix | null;
  cholesky: CholeskyDecomposition | null;
} {
  const count = precision.rows;
  const cholesky = new CholeskyDecomposition(precision);
  if (cholesky.isPositiveDefinite()) {
    const solved = cholesky.solve(target).to1DArray();
    if (solved.every(Number.isFinite)) {
      return {
        coefficients: Float64Array.from(solved),
        covariance: null,
        cholesky,
      };
    }
  }

  // Fallback to SVD pseudoinverse when system is rank-deficient or unregularized (alpha = 0)
  const svd = new SingularValueDecomposition(precision);
  const s = svd.diagonal;
  const maxS = s.length > 0 ? Math.max(...s) : 0;
  const cutoff = maxS * count * Number.EPSILON;
  const u = svd.leftSingularVectors;
  const v = svd.rightSingularVectors;

  const utb = new Float64Array(count);
  for (let j = 0; j < count; j++) {
    let sum = 0;
    for (let i = 0; i < count; i++) sum += u.get(i, j) * target.get(i, 0);
    utb[j] = s[j] > cutoff ? sum / s[j] : 0;
  }

  const coeff = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    let sum = 0;
    for (let j = 0; j < count; j++) sum += v.get(i, j) * utb[j];
    coeff[i] = sum;
  }

  const cov = new Matrix(count, count);
  for (let i = 0; i < count; i++) {
    for (let k = 0; k <= i; k++) {
      let sum = 0;
      for (let j = 0; j < count; j++) {
        if (s[j] > cutoff) sum += (v.get(i, j) * u.get(k, j)) / s[j];
      }
      cov.set(i, k, sum);
      cov.set(k, i, sum);
    }
  }

  return { coefficients: coeff, covariance: cov, cholesky: null };
}

function propagateModelUncertainty(
  columns: readonly Float64Array[],
  coefficients: Float64Array,
  cholesky: CholeskyDecomposition | null,
  fallbackCovariance: Matrix | null,
  rows: number,
  validRows: readonly boolean[],
  seed?: number,
): Float64Array {
  const count = coefficients.length;
  const covariance = cholesky ? cholesky.solve(Matrix.eye(count)) : fallbackCovariance;
  if (!covariance) return new Float64Array(rows);

  for (let i = 0; i < count; i++) {
    for (let j = 0; j < i; j++) {
      const sym = 0.5 * (covariance.get(i, j) + covariance.get(j, i));
      covariance.set(i, j, sym);
      covariance.set(j, i, sym);
    }
  }

  // Factorize covariance via Cholesky, or eigendecomposition-free SVD fallback if semidefinite
  let factorMatrix: Matrix;
  const cholCov = new CholeskyDecomposition(covariance);
  if (cholCov.isPositiveDefinite()) {
    factorMatrix = cholCov.lowerTriangularMatrix;
  } else {
    const svd = new SingularValueDecomposition(covariance);
    const s = svd.diagonal;
    const u = svd.leftSingularVectors;
    factorMatrix = new Matrix(count, count);
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < count; j++) {
        factorMatrix.set(i, j, u.get(i, j) * Math.sqrt(Math.max(0, s[j])));
      }
    }
  }

  const normal = createNormalRng(createPrng(seed));
  const samples: number[][] = Array.from({ length: rows }, () => []);
  const noise = new Float64Array(count);
  const weights = new Float64Array(count);

  for (let draw = 0; draw < 100; draw++) {
    for (let j = 0; j < count; j++) noise[j] = normal();
    for (let i = 0; i < count; i++) {
      let value = coefficients[i];
      for (let j = 0; j < count; j++) value += factorMatrix.get(i, j) * noise[j];
      weights[i] = value;
    }
    const drawModel = multiplyDesignColumns(columns, weights, rows, validRows);
    for (let row = 0; row < rows; row++) {
      if (validRows[row]) samples[row].push(drawModel[row]);
    }
  }

  const modelError = new Float64Array(rows);
  for (let row = 0; row < rows; row++) {
    if (!validRows[row]) {
      modelError[row] = NaN;
      continue;
    }
    const rowSamples = samples[row];
    rowSamples.sort((a, b) => a - b);
    const center = quantile(rowSamples, 0.5);
    modelError[row] =
      0.5 *
      (Math.abs(quantile(rowSamples, 0.16) - center) +
        Math.abs(quantile(rowSamples, 0.84) - center));
  }
  return modelError;
}

export interface GaussianPriorFitResult {
  coefficients: Float64Array;
  model: Float64Array;
  modelError: Float64Array;
  fitMask: boolean[];
}

/**
 * Gaussian prior ridge regression with iterative sigma clipping, matching
 * CBVCorrector.correct_gaussian_prior() + RegressionCorrector.correct().
 * Prior width: sigma = median(fluxError) / sqrt(|alpha|), or uniform (Infinity) when alpha === 0.
 * Subtracts median(model) so the light curve median flux is preserved.
 */
export function fitGaussianPriorRegression(
  columns: readonly Float64Array[],
  flux: Float64Array,
  fluxError: Float64Array,
  cadenceMask: readonly boolean[],
  alpha: number,
  sigma = 5,
  niters = 5,
  propagateErrors = false,
  randomSeed?: number,
): GaussianPriorFitResult {
  const rows = flux.length;
  const cols = columns.length;
  if (cols === 0) throw new Error("CBV design matrix has no columns.");

  const validRows = new Array<boolean>(rows);
  for (let r = 0; r < rows; r++) {
    let finite = Number.isFinite(flux[r]) && Number.isFinite(fluxError[r]) && fluxError[r] > 0;
    if (finite) {
      for (let c = 0; c < cols; c++) {
        if (!Number.isFinite(columns[c][r])) {
          finite = false;
          break;
        }
      }
    }
    validRows[r] = finite;
  }

  const baseMask = validRows.map((ok, r) => ok && Boolean(cadenceMask[r]));
  const medianErr = median(fluxError);
  const priorSigma = alpha === 0 ? Infinity : medianErr / Math.sqrt(Math.abs(alpha));
  const priorInvVar =
    Number.isFinite(priorSigma) && priorSigma > 0 ? 1 / (priorSigma * priorSigma) : 0;

  let outlierMask = new Array<boolean>(rows).fill(false);
  let coefficients: Float64Array = new Float64Array(cols);
  let lastPrecision: number[][] = [];
  let finalMask = baseMask.slice();

  const iterations = Math.max(1, Math.floor(niters));
  for (let iter = 0; iter < iterations; iter++) {
    const tmpMask = baseMask.map((on, r) => on && !outlierMask[r]);
    if (!tmpMask.some(Boolean)) {
      throw new Error("No cadences remain in the CBV Gaussian prior fit.");
    }
    finalMask = tmpMask;

    const precision = new Matrix(cols, cols);
    const selectedRows = tmpMask.flatMap((selected, row) => (selected ? [row] : []));
    const weightedFlux = Float64Array.from(
      selectedRows,
      (row) => flux[row] / (fluxError[row] * fluxError[row]),
    );
    // Boolean selection produces C-contiguous X, so X.T is F contiguous.
    // B = X.T.dot(flux / flux_err**2), not (X / variance).T.dot(flux).
    const transposeColumns = selectedRows.map((row) =>
      Float64Array.from(columns, (column) => column[row]),
    );
    const target = multiplyDenseColumnMajor(transposeColumns, weightedFlux, cols);

    for (const r of selectedRows) {
      const variance = fluxError[r] * fluxError[r];
      for (let i = 0; i < cols; i++) {
        for (let j = 0; j < cols; j++) {
          // A = X.T.dot(X / flux_err[:, None]**2). Division must happen
          // before multiplication, and GEMM contracts each accumulation.
          // Compute both triangles: finite-precision A need not be symmetric.
          precision.set(
            i,
            j,
            fusedMultiplyAdd(columns[i][r], columns[j][r] / variance, precision.get(i, j)),
          );
        }
      }
    }

    for (let i = 0; i < cols; i++) {
      precision.set(i, i, precision.get(i, i) + priorInvVar);
    }

    // RegressionCorrector uses np.linalg.solve (DGESV/pivoted LU), including
    // for positive-definite systems. Cholesky changes coefficient rounding.
    lastPrecision = precision.to2DArray();
    coefficients = solveDenseLinearSystem(lastPrecision, target);

    const iterModel = multiplyDesignColumns(columns, coefficients, rows, validRows);
    const residuals = new Float64Array(rows);
    for (let r = 0; r < rows; r++) residuals[r] = flux[r] - iterModel[r];

    const clipped = sigmaClip(residuals, tmpMask, sigma);
    outlierMask = outlierMask.map((on, r) => on || clipped[r]);
  }

  const rawModel = multiplyDesignColumns(columns, coefficients, rows, validRows);
  const modelMed = median(rawModel);
  const model = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    model[r] = validRows[r] ? rawModel[r] - modelMed : NaN;
  }

  // Only form the inverse when requested, using the same full precision
  // matrix as the coefficient solve rather than silently symmetrizing it.
  const covariance = propagateErrors ? new Matrix(cols, cols) : null;
  if (covariance) {
    for (let col = 0; col < cols; col++) {
      const unit = new Float64Array(cols);
      unit[col] = 1;
      const solution = solveDenseLinearSystem(lastPrecision, unit);
      for (let row = 0; row < cols; row++) covariance.set(row, col, solution[row]);
    }
  }
  const modelError = propagateErrors
    ? propagateModelUncertainty(
        columns,
        coefficients,
        null,
        covariance,
        rows,
        validRows,
        randomSeed,
      )
    : Float64Array.from(validRows, (ok) => (ok ? 0 : NaN));

  return {
    coefficients,
    model,
    modelError,
    fitMask: finalMask,
  };
}

function softThreshold(value: number, threshold: number): number {
  if (value > threshold) return value - threshold;
  if (value < -threshold) return value + threshold;
  return 0;
}

/**
 * Cyclic coordinate descent ElasticNet matching sklearn.linear_model.ElasticNet(fit_intercept=False).
 * Minimizes: (1 / (2 * n)) * ||y - X w||_2^2 + alpha * l1Ratio * ||w||_1 + 0.5 * alpha * (1 - l1Ratio) * ||w||_2^2.
 */
export function fitElasticNet(
  columns: readonly Float64Array[],
  y: Float64Array,
  alpha: number,
  l1Ratio = 0.01,
  maxIter = 1000,
  tol = 1e-4,
  mask?: readonly boolean[],
): Float64Array {
  const p = columns.length;
  if (p === 0) throw new Error("ElasticNet design matrix has no columns.");
  if (!Number.isFinite(alpha) || alpha < 0) {
    throw new Error("ElasticNet alpha must be a non-negative finite number.");
  }
  if (!Number.isFinite(l1Ratio) || l1Ratio < 0 || l1Ratio > 1) {
    throw new Error("ElasticNet l1_ratio must be in [0, 1].");
  }
  if (!Number.isFinite(tol) || tol <= 0) {
    throw new Error("ElasticNet tol must be positive.");
  }

  const activeRows: number[] = [];
  for (let r = 0; r < y.length; r++) {
    if (mask && !mask[r]) continue;
    if (!Number.isFinite(y[r])) continue;
    let rowFinite = true;
    for (let j = 0; j < p; j++) {
      if (!Number.isFinite(columns[j][r])) {
        rowFinite = false;
        break;
      }
    }
    if (rowFinite) activeRows.push(r);
  }

  const n = activeRows.length;
  if (n === 0) throw new Error("No valid cadences remain for ElasticNet fitting.");

  const yMasked = new Float64Array(n);
  let yNormSq = 0;
  for (let i = 0; i < n; i++) {
    const val = y[activeRows[i]];
    yMasked[i] = val;
    yNormSq += val * val;
  }

  const xCols = columns.map((col) => {
    const arr = new Float64Array(n);
    for (let i = 0; i < n; i++) arr[i] = col[activeRows[i]];
    return arr;
  });

  const alphaScaled = n * alpha * l1Ratio;
  const betaScaled = n * alpha * (1 - l1Ratio);

  // Pure Ridge / unregularized OLS exact solve when L1 term is zero
  if (alphaScaled === 0) {
    const precision = new Matrix(p, p);
    const target = Matrix.zeros(p, 1);
    for (let i = 0; i < p; i++) {
      let rhs = 0;
      const xi = xCols[i];
      for (let r = 0; r < n; r++) rhs += xi[r] * yMasked[r];
      target.set(i, 0, rhs);
      for (let j = 0; j <= i; j++) {
        const xj = xCols[j];
        let dot = 0;
        for (let r = 0; r < n; r++) dot += xi[r] * xj[r];
        precision.set(i, j, dot + (i === j ? betaScaled : 0));
        if (j < i) precision.set(j, i, dot);
      }
    }
    return solveNormalEquations(precision, target).coefficients;
  }

  const colNormSq = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    const xj = xCols[j];
    let sum = 0;
    for (let i = 0; i < n; i++) sum += xj[i] * xj[i];
    colNormSq[j] = sum;
  }

  const w = new Float64Array(p);
  const residual = Float64Array.from(yMasked);
  const dualGapTol = yNormSq > 0 ? tol * 0.5 * yNormSq : tol;
  const iterations = Math.max(1, Math.floor(maxIter));

  for (let iter = 0; iter < iterations; iter++) {
    let wMax = 0;
    let dWMax = 0;

    for (let j = 0; j < p; j++) {
      const denom = colNormSq[j] + betaScaled;
      if (denom === 0) continue;

      const xj = xCols[j];
      const wOld = w[j];
      let dot = 0;
      for (let i = 0; i < n; i++) dot += xj[i] * residual[i];
      const c = dot + wOld * colNormSq[j];
      const wNew = softThreshold(c, alphaScaled) / denom;
      const diff = wNew - wOld;

      if (diff !== 0) {
        w[j] = wNew;
        for (let i = 0; i < n; i++) residual[i] -= xj[i] * diff;
      }

      const absW = Math.abs(wNew);
      const absDiff = Math.abs(diff);
      if (absW > wMax) wMax = absW;
      if (absDiff > dWMax) dWMax = absDiff;
    }

    if (wMax === 0 || dWMax / wMax < tol || iter === iterations - 1) {
      let dualNormXtA = 0;
      let wL1 = 0;
      let wL2Sq = 0;
      for (let j = 0; j < p; j++) {
        const xj = xCols[j];
        let dot = 0;
        for (let i = 0; i < n; i++) dot += xj[i] * residual[i];
        const grad = Math.abs(dot - betaScaled * w[j]);
        if (grad > dualNormXtA) dualNormXtA = grad;
        wL1 += Math.abs(w[j]);
        wL2Sq += w[j] * w[j];
      }

      let rNorm2 = 0;
      let rDotY = 0;
      for (let i = 0; i < n; i++) {
        rNorm2 += residual[i] * residual[i];
        rDotY += residual[i] * yMasked[i];
      }

      let cScale = 1;
      let gap: number;
      if (dualNormXtA > alphaScaled) {
        cScale = alphaScaled / dualNormXtA;
        gap = 0.5 * (rNorm2 + rNorm2 * cScale * cScale);
      } else {
        gap = rNorm2;
      }
      gap += alphaScaled * wL1 - cScale * rDotY + 0.5 * betaScaled * (1 + cScale * cScale) * wL2Sq;

      if (gap <= dualGapTol) break;
    }
  }

  return w;
}
