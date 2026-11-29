/*! Numerical, spline, thruster-finding, and regression stages adapted from Lightkurve.
 * Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * SFFCorrector helpers (_estimate_arclength, _get_thruster_firings, _get_window_points):
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
 * RegressionCorrector fitting, sigma clipping, and uncertainty propagation:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * Dense and sparse B-spline design matrices:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/designmatrix.py
 * Dense de Boor evaluator adapted from SciPy, Copyright (c) 2001-2002 Enthought,
 * Inc., 2003 SciPy Developers; BSD-3-Clause, see SCIPY_LICENSE:
 * https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/src/__fitpack.cc
 */
import {
  CholeskyDecomposition,
  EigenvalueDecomposition,
  LuDecomposition,
  Matrix,
  SingularValueDecomposition,
} from "ml-matrix";
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";
import { multiplyDenseColumnMajor } from "../../numerics/blas/blas-dense-column-major";
import { multiplyDenseRowMajor } from "../../numerics/blas/blas-dense-row-major";
import { solveDenseLinearSystem } from "../../numerics/lapack/lapack-linear-solve";
import { fitGaussianMinpack } from "./sff-gaussian-fit";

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
  target: Matrix;
  cholesky: CholeskyDecomposition | null;
}

export { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";

export function mean(values: ArrayLike<number>): number {
  const round = values instanceof Float32Array ? Math.fround : (value: number) => value;
  return values.length ? round(numpySum(values) / values.length) : NaN;
}

/** NumPy's contiguous pairwise sum. Preserves the source scalar dtype.
 * Copyright (c) 2005-2025, NumPy Developers; see NUMPY_LICENSE.
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/umath/loops_utils.h.src
 */
export function numpySum(values: ArrayLike<number>, start = 0, length = values.length): number {
  const round = values instanceof Float32Array ? Math.fround : (value: number) => value;
  if (length < 8) {
    let sum = -0;
    for (let i = start; i < start + length; i++) sum = round(sum + values[i]);
    return sum;
  }
  if (length > 128) {
    const half = Math.floor(length / 2 / 8) * 8;
    return round(numpySum(values, start, half) + numpySum(values, start + half, length - half));
  }
  const lanes = Array.from({ length: 8 }, (_, i) => values[start + i]);
  const end = start + length - (length % 8);
  for (let i = start + 8; i < end; i += 8) {
    for (let lane = 0; lane < 8; lane++) lanes[lane] = round(lanes[lane] + values[i + lane]);
  }
  let sum = round(
    round(round(lanes[0] + lanes[1]) + round(lanes[2] + lanes[3])) +
      round(round(lanes[4] + lanes[5]) + round(lanes[6] + lanes[7])),
  );
  for (let i = end; i < start + length; i++) sum = round(sum + values[i]);
  return sum;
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
  const round = values instanceof Float32Array ? Math.fround : (value: number) => value;
  return sorted.length % 2 ? sorted[mid] : round(round(sorted[mid - 1] + sorted[mid]) / 2);
}

export function populationStd(values: ArrayLike<number>): number {
  if (!values.length) return 0;
  const Storage = values instanceof Float32Array ? Float32Array : Float64Array;
  const round = Storage === Float32Array ? Math.fround : (value: number) => value;
  const center = mean(values);
  const square = new Storage(values.length);
  for (let i = 0; i < values.length; i++) {
    const delta = round(values[i] - center);
    square[i] = round(delta * delta);
  }
  return round(Math.sqrt(round(numpySum(square) / values.length)));
}

function quantileFromSorted(sorted: readonly number[], probability: number): number {
  if (sorted.length === 0) return NaN;
  const clamped = Math.min(1, Math.max(0, probability));
  const position = (sorted.length - 1) * clamped;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  const fraction = position - low;
  const delta = sorted[high] - sorted[low];
  // NumPy's _lerp evaluates from the nearer end to reduce cancellation.
  return fraction >= 0.5 ? sorted[high] - delta * (1 - fraction) : sorted[low] + delta * fraction;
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
    arclength[i] = Math.sqrt(col[i] * col[i] + row[i] * row[i]);
  }
  return arclength;
}

/** Weighted Gaussian fit using the same MINPACK LMDER path as Astropy. */
export function fitGaussian1dLM(
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  weights?: ArrayLike<number> | null,
  initial: Partial<Gaussian1dParams> = {},
): Gaussian1dParams {
  return fitGaussianMinpack(x, y, weights, initial);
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
  const requestedStep = 0.0001;
  // np.arange fills using (start + requested_step) - start, not the nominal
  // decimal step. Preserve the resulting edges and inclusive final boundary.
  const step = minEdge + requestedStep - minEdge;
  const nEdges = 10000;
  const nBins = nEdges - 1;
  const edges = Float64Array.from({ length: nEdges }, (_, i) => minEdge + i * step);
  const maxEdge = edges[nBins];
  const counts = new Float64Array(nBins);
  let inRange = 0;

  for (let i = 0; i < n; i++) {
    const v = d2adt2[i];
    if (!Number.isFinite(v) || v < minEdge || v > maxEdge) continue;
    let left = 0;
    let right = nEdges;
    while (left < right) {
      const middle = (left + right) >>> 1;
      if (edges[middle] <= v) left = middle + 1;
      else right = middle;
    }
    const bin = Math.min(left - 1, nBins - 1);
    counts[bin]++;
    inRange++;
  }

  let stddev = 0.01;
  if (inRange > 0) {
    const density = new Float64Array(nBins);
    const weights = new Float64Array(nBins);
    const xbins = new Float64Array(nBins);
    for (let i = 0; i < nBins; i++) {
      // np.histogram(density=True): counts / diff(edges) / sample_count.
      xbins[i] = edges[i + 1] - step;
      const d = counts[i] / (edges[i + 1] - edges[i]) / inRange;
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
      quantileFromSorted(sorted, (100 * ((i + 1) * (1 / (inside + 1)))) / 100),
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
    let interval = degree;
    while (interval < terms - 1 && xi >= fullKnots[interval + 1]) interval++;
    // FITPACK's de Boor evaluation, used by scipy.interpolate.splev in Patsy.
    // Dividing the previous basis first is observably different from dividing
    // each coordinate difference first in an equivalent Cox recurrence.
    const basis = new Float64Array(degree + 1);
    basis[0] = 1;
    for (let d = 1; d <= degree; d++) {
      const previous = basis.slice(0, d);
      basis[0] = 0;
      for (let j = 1; j <= d; j++) {
        const upper = fullKnots[interval + j];
        const lower = fullKnots[interval + j - d];
        if (upper === lower) {
          basis[j] = 0;
          continue;
        }
        const weight = previous[j - 1] / (upper - lower);
        basis[j - 1] = fusedMultiplyAdd(weight, upper - xi, basis[j - 1]);
        basis[j] = weight * (xi - lower);
      }
    }
    for (let j = 0; j <= degree; j++) {
      result[interval - degree + j][row] = basis[j];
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
  sparse = false,
  columnMajor = false,
): Float64Array {
  if (!sparse) {
    return columnMajor
      ? multiplyDenseColumnMajor(columns, coefficients, rows)
      : multiplyDenseRowMajor(columns, coefficients, rows);
  }
  const model = new Float64Array(rows);
  for (let col = 0; col < columns.length; col++) {
    const column = columns[col];
    const weight = coefficients[col];
    for (let row = 0; row < rows; row++) {
      // SparseDesignMatrixCollection stores sorted CSR row indices. Its
      // native matvec contracts each nonzero product into the row sum.
      if (column[row] !== 0) model[row] = fusedMultiplyAdd(column[row], weight, model[row]);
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
  flux: Float32Array | Float64Array,
  errors: Float32Array | Float64Array,
  mask: readonly boolean[],
  priorMu: readonly number[],
  priorSigma: readonly number[],
  sparse = false,
): RegressionFit {
  const count = columns.length;
  if (count === 0) {
    throw new Error("SFF regression requires at least one design-matrix column.");
  }
  const precision = new Matrix(count, count);
  const target = Matrix.zeros(count, 1);
  const roundVariance = errors instanceof Float32Array ? Math.fround : (value: number) => value;
  const roundWeightedFlux =
    flux instanceof Float32Array && errors instanceof Float32Array
      ? Math.fround
      : (value: number) => value;
  const selectedRows = mask.flatMap((selected, row) => (selected ? [row] : []));
  // Boolean selection creates a C-contiguous X, so X.T is F contiguous.
  // Dense GEMV uses different output blocks from the sparse CSC contraction.
  if (!sparse) {
    const transposeColumns = selectedRows.map((row) =>
      Float64Array.from(columns, (column) => column[row]),
    );
    const weightedFlux = Float64Array.from(selectedRows, (row) => {
      const variance = roundVariance(errors[row] * errors[row]);
      return roundWeightedFlux(flux[row] / variance);
    });
    const values = multiplyDenseColumnMajor(transposeColumns, weightedFlux, count);
    for (let i = 0; i < count; i++) target.set(i, 0, values[i]);
  }

  for (const row of selectedRows) {
    const variance = roundVariance(errors[row] * errors[row]);
    // Sparse RegressionCorrector materializes 1/variance in the uncertainty
    // dtype, then multiplies X by it. Dense regression instead divides X by
    // variance. Widening before the sparse reciprocal changes actual weights.
    const sparseInverseVariance = sparse ? roundVariance(1 / variance) : 0;
    const weightedFlux = roundWeightedFlux(flux[row] / variance);
    for (let i = 0; i < count; i++) {
      const ci = columns[i][row];
      if (ci === 0) continue;
      if (sparse) target.set(i, 0, fusedMultiplyAdd(ci, weightedFlux, target.get(i, 0)));
      for (let j = 0; j < count; j++) {
        const cj = columns[j][row];
        if (cj !== 0) {
          const weightedColumn = sparse ? cj * sparseInverseVariance : cj / variance;
          // The native dense GEMM and sparse CSC product both contract this
          // accumulation. Keeping a separately rounded product changes A.
          precision.set(i, j, fusedMultiplyAdd(ci, weightedColumn, precision.get(i, j)));
        }
      }
    }
  }

  for (let i = 0; i < count; i++) {
    const sigma = priorSigma[i];
    if (Number.isFinite(sigma)) {
      const invPriorVar = 1 / (sigma * sigma);
      precision.set(i, i, precision.get(i, i) + invPriorVar);
      target.set(i, 0, target.get(i, 0) + priorMu[i] / (sigma * sigma));
    }
  }

  const coefficients = Array.from(
    solveDenseLinearSystem(precision.to2DArray(), target.to1DArray()),
  );
  if (coefficients.some((value) => !Number.isFinite(value))) {
    throw new Error("SFF regression fit produced non-finite coefficients.");
  }
  return { coefficients, precision, target, cholesky: null };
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
  sparse = false,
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
    const drawModel = multiplyColumns(columns, weights, rows, sparse);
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
