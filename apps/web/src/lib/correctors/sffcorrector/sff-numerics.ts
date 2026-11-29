/*! Numerical, spline, thruster-finding, and regression stages adapted from Lightkurve.
 * Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * SFFCorrector helpers (_estimate_arclength, _get_thruster_firings, _get_window_points):
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
 * RegressionCorrector fitting, sigma clipping, and uncertainty propagation:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * Dense and sparse B-spline design matrices:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/designmatrix.py
 */
import {
  CholeskyDecomposition,
  EigenvalueDecomposition,
  LuDecomposition,
  Matrix,
  SingularValueDecomposition,
} from "ml-matrix";

export interface Gaussian1dParams {
  amplitude: number;
  mean: number;
  stddev: number;
}

export interface SplineBasisOptions {
  knots?: readonly number[];
  nKnots?: number;
  degree?: number;
}

export interface RegressionFit {
  coefficients: number[];
  precision: Matrix;
  cholesky: CholeskyDecomposition | null;
}

export function mean(values: ArrayLike<number>): number {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!Number.isFinite(value)) continue;
    sum += value;
    count++;
  }
  return count > 0 ? sum / count : NaN;
}

export function median(values: ArrayLike<number>): number {
  const sorted: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (Number.isFinite(value)) sorted.push(value);
  }
  if (sorted.length === 0) return NaN;
  sorted.sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function populationStd(values: ArrayLike<number>): number {
  let avg = 0;
  let square = 0;
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!Number.isFinite(value)) continue;
    const delta = value - avg;
    avg += delta / ++count;
    square += delta * (value - avg);
  }
  return count > 0 ? Math.sqrt(square / count) : 0;
}

function quantileFromSorted(sorted: readonly number[], probability: number): number {
  if (sorted.length === 0) return NaN;
  const clamped = Math.min(1, Math.max(0, probability));
  const position = (sorted.length - 1) * clamped;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

export function percentile(values: ArrayLike<number>, q: number): number {
  const sorted: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (Number.isFinite(value)) sorted.push(value);
  }
  sorted.sort((a, b) => a - b);
  return quantileFromSorted(sorted, q / 100);
}

/**
 * Exact 1D numerical gradient matching `numpy.gradient(values)` with unit spacing
 * (2nd-order central differences in the interior, 1st-order forward/backward at edges).
 */
export function gradient1d(values: ArrayLike<number>): Float64Array {
  const n = values.length;
  const out = new Float64Array(n);
  if (n <= 1) return out;
  out[0] = values[1] - values[0];
  out[n - 1] = values[n - 1] - values[n - 2];
  for (let i = 1; i < n - 1; i++) {
    out[i] = (values[i + 1] - values[i - 1]) / 2;
  }
  return out;
}

/**
 * Estimate centroid arclength following Lightkurve's `_estimate_arclength`.
 * Subtracts nanmin from col and row, rejects zero centroid motion, flips col
 * when col and row are anticorrelated, and returns `sqrt(col^2 + row^2)`.
 */
export function estimateArclength(
  centroidCol: ArrayLike<number>,
  centroidRow: ArrayLike<number>,
): Float64Array {
  const n = centroidCol.length;
  if (n !== centroidRow.length) {
    throw new Error("Centroid column and row arrays must have the same length.");
  }
  if (n === 0) {
    throw new Error("Centroid arrays must not be empty.");
  }
  let minCol = Infinity;
  let minRow = Infinity;
  for (let i = 0; i < n; i++) {
    const c = centroidCol[i];
    const r = centroidRow[i];
    if (Number.isFinite(c) && c < minCol) minCol = c;
    if (Number.isFinite(r) && r < minRow) minRow = r;
  }
  if (!Number.isFinite(minCol) || !Number.isFinite(minRow)) {
    throw new Error("Centroids contain NaN values.");
  }

  const col = new Float64Array(n);
  const row = new Float64Array(n);
  let hasMotion = false;
  let maxCol = -Infinity;
  let sumC = 0;
  let sumR = 0;
  let finiteCount = 0;
  for (let i = 0; i < n; i++) {
    const c = centroidCol[i] - minCol;
    const r = centroidRow[i] - minRow;
    col[i] = c;
    row[i] = r;
    if (Number.isFinite(c) && Number.isFinite(r)) {
      if (c !== 0 || r !== 0) hasMotion = true;
      if (c > maxCol) maxCol = c;
      sumC += c;
      sumR += r;
      finiteCount++;
    }
  }
  if (!hasMotion) {
    throw new Error(
      "Arclength cannot be computed because there is no centroid motion. Make sure that the aperture has at least two pixels.",
    );
  }

  if (finiteCount >= 2) {
    const meanC = sumC / finiteCount;
    const meanR = sumR / finiteCount;
    let covCR = 0;
    let varC = 0;
    for (let i = 0; i < n; i++) {
      const c = col[i];
      const r = row[i];
      if (!Number.isFinite(c) || !Number.isFinite(r)) continue;
      const dc = c - meanC;
      covCR += dc * (r - meanR);
      varC += dc * dc;
    }
    if (varC > 0 && covCR / varC < 0) {
      for (let i = 0; i < n; i++) {
        col[i] = maxCol - col[i];
      }
    }
  }

  const arclength = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    arclength[i] = Math.hypot(col[i], row[i]);
  }
  return arclength;
}

function solve3x3(a: Float64Array, b: Float64Array): [number, number, number] | null {
  // Gaussian elimination with partial pivoting on a 3x3 matrix stored row-major.
  const m = Float64Array.from(a);
  const rhs = Float64Array.from(b);
  for (let col = 0; col < 3; col++) {
    let pivotRow = col;
    let pivotAbs = Math.abs(m[col * 3 + col]);
    for (let row = col + 1; row < 3; row++) {
      const candidate = Math.abs(m[row * 3 + col]);
      if (candidate > pivotAbs) {
        pivotAbs = candidate;
        pivotRow = row;
      }
    }
    if (!(pivotAbs > 1e-30) || !Number.isFinite(pivotAbs)) return null;
    if (pivotRow !== col) {
      for (let j = col; j < 3; j++) {
        const tmp = m[col * 3 + j];
        m[col * 3 + j] = m[pivotRow * 3 + j];
        m[pivotRow * 3 + j] = tmp;
      }
      const tmpRhs = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tmpRhs;
    }
    const diag = m[col * 3 + col];
    for (let row = col + 1; row < 3; row++) {
      const factor = m[row * 3 + col] / diag;
      for (let j = col + 1; j < 3; j++) {
        m[row * 3 + j] -= factor * m[col * 3 + j];
      }
      rhs[row] -= factor * rhs[col];
    }
  }
  const x2 = rhs[2] / m[8];
  const x1 = (rhs[1] - m[5] * x2) / m[4];
  const x0 = (rhs[0] - m[1] * x1 - m[2] * x2) / m[0];
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2)) return null;
  return [x0, x1, x2];
}

/**
 * Weighted Levenberg-Marquardt 1D Gaussian fit matching Astropy's
 * `Gaussian1D(amplitude=100, mean=0, stddev=0.01)` + `LevMarLSQFitter()`.
 */
export function fitGaussian1dLM(
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  weights?: ArrayLike<number> | null,
  initial: Partial<Gaussian1dParams> = {},
): Gaussian1dParams {
  let amplitude = initial.amplitude ?? 100;
  let mu = initial.mean ?? 0;
  let stddev = initial.stddev ?? 0.01;
  if (!(Math.abs(stddev) > 0)) stddev = 0.01;

  // Retain only points with strictly positive finite weights (zero-weight bins do not affect LSQ).
  const ax: number[] = [];
  const ay: number[] = [];
  const aw: number[] = [];
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    const yi = y[i];
    const wi = weights ? weights[i] : 1;
    if (Number.isFinite(xi) && Number.isFinite(yi) && Number.isFinite(wi) && wi > 0) {
      ax.push(xi);
      ay.push(yi);
      aw.push(wi);
    }
  }
  if (ax.length === 0) {
    return { amplitude, mean: mu, stddev: Math.abs(stddev) };
  }

  const evaluateCost = (a: number, m: number, s: number): number => {
    let cost = 0;
    const invS = 1 / s;
    for (let i = 0; i < ax.length; i++) {
      const u = (ax[i] - m) * invS;
      const f = a * Math.exp(-0.5 * u * u);
      const r = aw[i] * (ay[i] - f);
      cost += r * r;
    }
    return cost;
  };

  let cost = evaluateCost(amplitude, mu, stddev);
  // Start with moderate damping and enforce positive stddev + Moré/Nielsen gain-ratio
  // control so Gauss-Newton overshoots cannot jump across stddev = 0 into a flat basin.
  let lambda = 1;
  const jtj = new Float64Array(9);
  const jtr = new Float64Array(3);
  const damped = new Float64Array(9);

  for (let iter = 0; iter < 200; iter++) {
    jtj.fill(0);
    jtr.fill(0);
    const invS = 1 / stddev;
    for (let i = 0; i < ax.length; i++) {
      const wi = aw[i];
      const u = (ax[i] - mu) * invS;
      const expVal = Math.exp(-0.5 * u * u);
      const f = amplitude * expVal;
      const r = wi * (ay[i] - f);
      const j0 = wi * expVal;
      const j1 = wi * f * u * invS;
      const j2 = wi * f * u * u * invS;

      jtj[0] += j0 * j0;
      jtj[1] += j0 * j1;
      jtj[2] += j0 * j2;
      jtj[4] += j1 * j1;
      jtj[5] += j1 * j2;
      jtj[8] += j2 * j2;

      jtr[0] += j0 * r;
      jtr[1] += j1 * r;
      jtr[2] += j2 * r;
    }
    jtj[3] = jtj[1];
    jtj[6] = jtj[2];
    jtj[7] = jtj[5];

    const diag0 = Math.max(jtj[0], 1e-8);
    const diag1 = Math.max(jtj[4], 1e-8);
    const diag2 = Math.max(jtj[8], 1e-8);

    let accepted = false;
    while (lambda <= 1e12) {
      damped.set(jtj);
      damped[0] += lambda * diag0;
      damped[4] += lambda * diag1;
      damped[8] += lambda * diag2;

      const step = solve3x3(damped, jtr);
      if (step) {
        const nextA = amplitude + step[0];
        const nextMu = mu + step[1];
        const nextS = stddev + step[2];
        if (nextS > 1e-12) {
          const nextCost = evaluateCost(nextA, nextMu, nextS);
          // Predicted cost reduction for sum(r^2): dp^T (lambda * D * dp + J^T r)
          const predicted =
            step[0] * (lambda * diag0 * step[0] + jtr[0]) +
            step[1] * (lambda * diag1 * step[1] + jtr[1]) +
            step[2] * (lambda * diag2 * step[2] + jtr[2]);
          const actual = cost - nextCost;
          const rho = predicted > 0 ? actual / predicted : -1;
          if (Number.isFinite(nextCost) && actual > 0 && rho > 1e-4) {
            const paramNorm = Math.hypot(amplitude, mu, stddev);
            const stepNorm = Math.hypot(step[0], step[1], step[2]);
            amplitude = nextA;
            mu = nextMu;
            stddev = nextS;
            cost = nextCost;
            lambda = Math.max(lambda * Math.max(1 / 3, 1 - (2 * rho - 1) ** 3), 1e-12);
            accepted = true;
            if (actual <= 1e-12 * (1 + cost) && stepNorm <= 1e-10 * (1 + paramNorm)) {
              return { amplitude, mean: mu, stddev: Math.abs(stddev) };
            }
            break;
          }
        }
      }
      lambda *= 4;
    }
    if (!accepted) break;
  }

  return { amplitude, mean: mu, stddev: Math.abs(stddev) };
}

/**
 * Detect K2 thruster-firing cadences from centroid arclength following
 * Lightkurve's `_get_thruster_firings`.
 */
export function findThrusterFirings(arclength: ArrayLike<number>): boolean[] {
  const n = arclength.length;
  if (n < 3) return new Array<boolean>(n).fill(false);

  const dadt = gradient1d(arclength);
  const d2adt2 = gradient1d(dadt);

  // Match np.histogram(d2adt2[isfinite], np.arange(-0.5, 0.5, 0.0001), density=True)
  const minEdge = -0.5;
  const step = 0.0001;
  const nEdges = 10000;
  const nBins = nEdges - 1;
  const maxEdge = minEdge + nBins * step;
  const counts = new Float64Array(nBins);
  let inRange = 0;

  for (let i = 0; i < n; i++) {
    const v = d2adt2[i];
    if (!Number.isFinite(v) || v < minEdge || v > maxEdge) continue;
    let bin = Math.floor((v - minEdge) / step);
    if (bin >= nBins) bin = nBins - 1;
    if (bin < 0) bin = 0;
    counts[bin]++;
    inRange++;
  }

  let stddev = 0.01;
  if (inRange > 0) {
    const density = new Float64Array(nBins);
    const weights = new Float64Array(nBins);
    const xbins = new Float64Array(nBins);
    const norm = 1 / (inRange * step);
    for (let i = 0; i < nBins; i++) {
      // Match xbins = h[1][1:] - np.median(np.diff(h[1])) == h[1][:-1]
      xbins[i] = minEdge + i * step;
      const d = counts[i] * norm;
      density[i] = d;
      weights[i] = Math.sqrt(d);
    }
    const fitted = fitGaussian1dLM(xbins, density, weights, {
      amplitude: 100,
      mean: 0,
      stddev: 0.01,
    });
    if (Number.isFinite(fitted.stddev) && fitted.stddev > 0) {
      stddev = fitted.stddev;
    }
  }

  const startOrEnd = (mode: "start" | "end"): boolean[] => {
    const threshold = mode === "start" ? -5 * stddev : 5 * stddev;
    const raw = new Array<boolean>(n);
    const numeric = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = d2adt2[i];
      const hit = Number.isFinite(v) && (mode === "start" ? v < threshold : v > threshold);
      raw[i] = hit;
      numeric[i] = hit ? 1 : 0;
    }

    const gradRaw = gradient1d(numeric);
    const splitPoints: number[] = [];
    for (let i = 0; i < n; i++) {
      if (gradRaw[i] === 0) splitPoints.push(i);
    }

    const out = new Array<boolean>(n).fill(false);
    let start = 0;
    for (let s = 0; s <= splitPoints.length; s++) {
      const end = s < splitPoints.length ? splitPoints[s] : n;
      if (end > start) {
        let maxAbs = -1;
        for (let i = start; i < end; i++) {
          if (raw[i]) {
            const absVal = Math.abs(dadt[i]);
            if (absVal > maxAbs) maxAbs = absVal;
          }
        }
        if (maxAbs >= 0) {
          for (let i = start; i < end; i++) {
            if (raw[i] && Math.abs(dadt[i]) === maxAbs) {
              out[i] = true;
            }
          }
        }
      }
      start = end;
    }
    return out;
  };

  const startHits = startOrEnd("start");
  const endHits = startOrEnd("end");
  const combined = new Array<boolean>(n);
  const combinedNumeric = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const hit = startHits[i] || endHits[i];
    combined[i] = hit;
    combinedNumeric[i] = hit ? 1 : 0;
  }

  const gradCombined = gradient1d(combinedNumeric);
  return combined.map((hit, i) => hit && gradCombined[i] >= 0);
}

/**
 * Compute SFF window boundary indices aligned to thruster firings and optional
 * user-supplied break indices, following Lightkurve's `_get_window_points`.
 */
export function computeWindowPoints(
  centroidCol: ArrayLike<number>,
  centroidRow: ArrayLike<number>,
  windows: number,
  arclength?: Float64Array | null,
  breakindex?: number | readonly number[] | null,
): number[] {
  const n = centroidCol.length;
  if (!Number.isInteger(windows) || windows < 1) {
    throw new Error("SFF `windows` must be an integer >= 1.");
  }
  const arc = arclength ?? estimateArclength(centroidCol, centroidRow);

  let breakindexes: number[] = [];
  if (breakindex !== null && breakindex !== undefined) {
    const rawBreaks = typeof breakindex === "number" ? [breakindex] : Array.from(breakindex);
    for (const b of rawBreaks) {
      if (!Number.isInteger(b) || b < 0 || b >= n) {
        throw new RangeError(`SFF \`breakindex\` value ${b} is out of bounds for length ${n}.`);
      }
    }
    if (!(rawBreaks.length === 1 && rawBreaks[0] === 0)) {
      breakindexes = [...new Set(rawBreaks.filter((b) => b > 0 && b < n))].sort((a, b) => a - b);
    }
  }

  if (windows === 1) {
    return breakindexes;
  }

  const dt = n / windows;
  const lowerIdx = [0, ...breakindexes];
  const upperIdx = [...breakindexes, n];
  const initialPoints: number[] = [];
  for (let seg = 0; seg < lowerIdx.length; seg++) {
    const a = lowerIdx[seg];
    const b = upperIdx[seg];
    if (b <= a) continue;
    const count = Math.ceil((b - a) / dt);
    for (let k = 0; k < count; k++) {
      const value = a + k * dt;
      if (value < b) initialPoints.push(Math.trunc(value));
    }
  }

  const thrusterMask = findThrusterFirings(arc);
  for (const b of breakindexes) {
    thrusterMask[b] = true;
  }
  const thrusterIndices: number[] = [];
  for (let i = 0; i < thrusterMask.length; i++) {
    if (thrusterMask[i]) thrusterIndices.push(i);
  }

  const breakSet = new Set(breakindexes);
  let snapped: number[];
  if (thrusterIndices.length > 0) {
    snapped = [];
    for (const wp of initialPoints) {
      if (breakSet.has(wp)) continue;
      let bestIdx = 0;
      let bestDist = Math.abs(thrusterIndices[0] - wp);
      for (let t = 1; t < thrusterIndices.length; t++) {
        const dist = Math.abs(thrusterIndices[t] - wp);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = t;
        }
      }
      snapped.push(thrusterIndices[bestIdx] + 1);
    }
  } else {
    snapped = initialPoints;
  }

  const merged = [...new Set([...snapped, ...breakindexes])].sort((a, b) => a - b);
  if (merged.length >= 2) {
    const diffs = new Float64Array(merged.length - 1);
    for (let i = 0; i < diffs.length; i++) {
      diffs[i] = merged[i + 1] - merged[i];
    }
    const medianLength = median(diffs);
    if (Number.isFinite(medianLength)) {
      if (merged.length > 0 && merged[0] < 0.4 * medianLength) {
        merged.shift();
      }
      if (merged.length > 0 && merged[merged.length - 1] > n - 0.4 * medianLength) {
        merged.pop();
      }
    }
  }

  return merged.filter((wp) => wp > 0 && wp < n);
}

/**
 * Dense B-spline basis columns matching `lightkurve.correctors.designmatrix.create_spline_matrix`
 * (`patsy.bs(x, knots=..., degree=..., include_intercept=True) - 1` or `df=nKnots`).
 */
export function createSplineColumns(x: Float64Array, options: SplineBasisOptions): Float64Array[] {
  const degree = options.degree ?? 3;
  if (!Number.isInteger(degree) || degree < 0) {
    throw new Error("Spline degree must be a non-negative integer.");
  }
  const n = x.length;
  if (n === 0) return [];

  const sorted = Array.from(x).sort((a, b) => a - b);
  const min = sorted[0];
  const max = sorted[n - 1];
  if (!(max > min)) {
    return [new Float64Array(n).fill(1)];
  }

  let interior: number[];
  if (options.knots !== undefined) {
    interior = Array.from(options.knots).sort((a, b) => a - b);
  } else if (options.nKnots !== undefined) {
    const terms = options.nKnots;
    if (!Number.isInteger(terms) || terms < degree + 1) {
      throw new Error(
        `Spline n_knots (${terms}) must be at least ${degree + 1} for degree ${degree}.`,
      );
    }
    const inside = terms - degree - 1;
    interior = Array.from({ length: inside }, (_, i) =>
      quantileFromSorted(sorted, (i + 1) / (inside + 1)),
    );
  } else {
    throw new Error("Pass either `knots` or `nKnots` to createSplineColumns.");
  }

  const terms = interior.length + degree + 1;
  const fullKnots = [
    ...Array<number>(degree + 1).fill(min),
    ...interior,
    ...Array<number>(degree + 1).fill(max),
  ];
  const result = Array.from({ length: terms }, () => new Float64Array(n));

  for (let row = 0; row < n; row++) {
    const xi = x[row];
    let basis = new Float64Array(fullKnots.length - 1);
    for (let i = 0; i < basis.length; i++) {
      if (xi >= fullKnots[i] && xi < fullKnots[i + 1]) {
        basis[i] = 1;
      }
    }
    if (xi === max) {
      basis[terms - 1] = 1;
    }
    for (let d = 1; d <= degree; d++) {
      const next = new Float64Array(fullKnots.length - d - 1);
      for (let i = 0; i < next.length; i++) {
        const left = fullKnots[i + d] - fullKnots[i];
        const right = fullKnots[i + d + 1] - fullKnots[i + 1];
        next[i] =
          (left ? ((xi - fullKnots[i]) / left) * basis[i] : 0) +
          (right ? ((fullKnots[i + d + 1] - xi) / right) * basis[i + 1] : 0);
      }
      basis = next;
    }
    for (let col = 0; col < terms; col++) {
      result[col][row] = basis[col];
    }
  }
  return result;
}

/**
 * Sparse-reference B-spline basis columns matching
 * `lightkurve.correctors.designmatrix.create_sparse_spline_matrix`.
 */
export function createSparseSplineColumns(
  x: Float64Array,
  options: SplineBasisOptions,
): Float64Array[] {
  const degree = options.degree ?? 3;
  if (!Number.isInteger(degree) || degree < 0) {
    throw new Error("Spline degree must be a non-negative integer.");
  }
  const n = x.length;
  if (n === 0) return [];

  const sortedIndices = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b]);
  const min = x[sortedIndices[0]];
  const max = x[sortedIndices[n - 1]];
  if (!(max > min)) {
    return [new Float64Array(n).fill(1)];
  }
  if (degree === 0 && options.knots === undefined && options.nKnots === 1) {
    return [new Float64Array(n).fill(1)];
  }

  let internal: number[];
  if (options.knots !== undefined) {
    internal = Array.from(options.knots);
  } else if (options.nKnots !== undefined) {
    const terms = options.nKnots;
    if (!Number.isInteger(terms) || terms <= degree) {
      throw new Error("Sparse spline n_knots must be greater than degree.");
    }
    const groups = terms - degree;
    const quotient = Math.floor(n / groups);
    const remainder = n % groups;
    internal = [];
    let end = 0;
    for (let group = 0; group < groups - 1; group++) {
      end += quotient + (group < remainder ? 1 : 0);
      const index = sortedIndices[end - 1];
      const next = index + 1 < n ? x[index + 1] : x[index];
      internal.push((x[index] + next) / 2);
    }
  } else {
    throw new Error("Pass either `knots` or `nKnots` to createSparseSplineColumns.");
  }

  const unique = [...new Set([min, ...internal, max])].sort((a, b) => a - b);
  const knots = [
    ...Array<number>(Math.max(0, degree - 1)).fill(min),
    ...unique,
    ...Array<number>(degree).fill(max),
  ];
  const knot = (i: number) => knots[i < 0 ? knots.length + i : i];

  function basis(xi: number, order: number, i: number): number {
    if (order === 0) return xi >= knot(i) && xi <= knot(i + 1) ? 1 : 0;
    const left = knot(i + order) - knot(i);
    const right = knot(i + order + 1) - knot(i + 1);
    return (
      (left ? ((xi - knot(i)) / left) * basis(xi, order - 1, i) : 0) +
      (right ? ((knot(i + order + 1) - xi) / right) * basis(xi, order - 1, i + 1) : 0)
    );
  }

  const result: Float64Array[] = [];
  for (let i = -1; i < knots.length - degree - 1; i++) {
    const column = new Float64Array(n);
    let sum = 0;
    for (let row = 0; row < n; row++) {
      const value = basis(x[row], degree, i);
      column[row] = value;
      sum += value;
    }
    if (sum !== 0) result.push(column);
  }
  return result.length > 0 ? result : [new Float64Array(n).fill(1)];
}

export function multiplyColumns(
  columns: readonly Float64Array[],
  coefficients: ArrayLike<number>,
  rows: number,
): Float64Array {
  const model = new Float64Array(rows);
  for (let col = 0; col < columns.length; col++) {
    const column = columns[col];
    const weight = coefficients[col];
    for (let row = 0; row < rows; row++) {
      model[row] += column[row] * weight;
    }
  }
  return model;
}

function solveLinearSystem(
  matrix: Matrix,
  rhs: Matrix,
): {
  solution: Matrix;
  cholesky: CholeskyDecomposition | null;
} {
  const cholesky = new CholeskyDecomposition(matrix);
  if (cholesky.isPositiveDefinite()) {
    return { solution: cholesky.solve(rhs), cholesky };
  }
  const lu = new LuDecomposition(matrix);
  if (!lu.isSingular()) {
    return { solution: lu.solve(rhs), cholesky: null };
  }
  const svd = new SingularValueDecomposition(matrix);
  return { solution: svd.solve(rhs), cholesky: null };
}

/**
 * Solve Gaussian-prior weighted linear regression matching
 * `RegressionCorrector._fit_coefficients`.
 */
export function fitRegressionCoefficients(
  columns: readonly Float64Array[],
  flux: Float64Array,
  errors: Float64Array,
  mask: readonly boolean[],
  priorMu: readonly number[],
  priorSigma: readonly number[],
): RegressionFit {
  const count = columns.length;
  if (count === 0) {
    throw new Error("SFF regression requires at least one design-matrix column.");
  }
  const precision = new Matrix(count, count);
  const target = Matrix.zeros(count, 1);

  for (let row = 0; row < flux.length; row++) {
    if (!mask[row]) continue;
    const invVar = 1 / (errors[row] * errors[row]);
    for (let i = 0; i < count; i++) {
      const ci = columns[i][row];
      if (ci === 0) continue;
      const weighted = ci * invVar;
      target.set(i, 0, target.get(i, 0) + weighted * flux[row]);
      for (let j = 0; j <= i; j++) {
        const cj = columns[j][row];
        if (cj !== 0) {
          precision.set(i, j, precision.get(i, j) + weighted * cj);
        }
      }
    }
  }

  for (let i = 0; i < count; i++) {
    const sigma = priorSigma[i];
    if (Number.isFinite(sigma)) {
      const invPriorVar = 1 / (sigma * sigma);
      precision.set(i, i, precision.get(i, i) + invPriorVar);
      target.set(i, 0, target.get(i, 0) + priorMu[i] * invPriorVar);
    }
    for (let j = 0; j < i; j++) {
      precision.set(j, i, precision.get(i, j));
    }
  }

  const { solution, cholesky } = solveLinearSystem(precision, target);
  const coefficients = solution.to1DArray();
  if (coefficients.some((value) => !Number.isFinite(value))) {
    throw new Error("SFF regression fit produced non-finite coefficients.");
  }
  return { coefficients, precision, cholesky };
}

/**
 * 100-draw, 16/84-percentile Monte Carlo model-uncertainty estimator matching
 * `RegressionCorrector.correct(propagate_errors=True)`.
 */
export function modelUncertainty(
  columns: readonly Float64Array[],
  coefficients: readonly number[],
  precision: Matrix,
  cholesky: CholeskyDecomposition | null,
  rows: number,
  seed?: number,
): Float64Array {
  const dim = coefficients.length;
  const eye = Matrix.eye(dim);
  const covariance = cholesky ? cholesky.solve(eye) : solveLinearSystem(precision, eye).solution;

  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < i; j++) {
      const sym = (covariance.get(i, j) + covariance.get(j, i)) / 2;
      covariance.set(i, j, sym);
      covariance.set(j, i, sym);
    }
  }

  const covChol = new CholeskyDecomposition(covariance);
  let sampleWeights: (noise: number[]) => number[];
  if (covChol.isPositiveDefinite()) {
    const lower = covChol.lowerTriangularMatrix;
    sampleWeights = (noise) =>
      coefficients.map((base, i) => {
        let value = base;
        for (let j = 0; j <= i; j++) value += lower.get(i, j) * noise[j];
        return value;
      });
  } else {
    // Symmetric eigendecomposition fallback matches numpy's multivariate_normal
    // for nearly-singular covariance matrices.
    const eig = new EigenvalueDecomposition(covariance, { assumeSymmetric: true });
    const vectors = eig.eigenvectorMatrix;
    const scales = eig.realEigenvalues.map((v) => (v > 0 ? Math.sqrt(v) : 0));
    sampleWeights = (noise) => {
      const scaled = noise.map((z, k) => z * scales[k]);
      return coefficients.map((base, i) => {
        let value = base;
        for (let k = 0; k < dim; k++) value += vectors.get(i, k) * scaled[k];
        return value;
      });
    };
  }

  let state = seed === undefined ? 0 : seed | 0;
  const random =
    seed === undefined
      ? Math.random
      : () => {
          state = (state + 0x6d2b79f5) | 0;
          let value = Math.imul(state ^ (state >>> 15), 1 | state);
          value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
          return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
        };
  const normal = () =>
    Math.sqrt(-2 * Math.log(Math.max(Number.MIN_VALUE, random()))) *
    Math.cos(2 * Math.PI * random());

  const samples = Array.from({ length: rows }, () => new Array<number>(100));
  for (let draw = 0; draw < 100; draw++) {
    const noise = Array.from({ length: dim }, normal);
    const weights = sampleWeights(noise);
    const drawModel = multiplyColumns(columns, weights, rows);
    for (let row = 0; row < rows; row++) {
      samples[row][draw] = drawModel[row];
    }
  }

  return Float64Array.from(samples, (sample) => {
    sample.sort((a, b) => a - b);
    const center = quantileFromSorted(sample, 0.5);
    return (
      (Math.abs(quantileFromSorted(sample, 0.16) - center) +
        Math.abs(quantileFromSorted(sample, 0.84) - center)) /
      2
    );
  });
}

/**
 * Iterative sigma clipping matching Astropy's `sigma_clip` defaults
 * (median center, population standard deviation, maxiters=5).
 */
export function sigmaClip(
  residuals: Float64Array,
  mask: readonly boolean[],
  sigma: number,
): boolean[] {
  const clipped = mask.map((selected) => !selected);
  for (let iteration = 0; iteration < 5; iteration++) {
    const sample: number[] = [];
    for (let row = 0; row < residuals.length; row++) {
      if (!clipped[row] && Number.isFinite(residuals[row])) {
        sample.push(residuals[row]);
      }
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
