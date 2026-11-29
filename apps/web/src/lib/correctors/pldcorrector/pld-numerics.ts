/*! Regression and spline stages adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE. Production notices: pld-third-party-notices.txt.
 * Sources pinned to the port's reference revision:
 * Regression fitting, clipping, and uncertainty propagation:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * Design-matrix PCA and dense/sparse splines:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/designmatrix.py
 */
import { CholeskyDecomposition, Matrix, SingularValueDecomposition } from "ml-matrix";

export function median(values: ArrayLike<number>) {
  const sorted = Array.from(values)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function populationStd(values: ArrayLike<number>) {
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
  return Math.sqrt(square / count);
}

/** NumPy's contiguous float32 pairwise reduction; see NUMPY_LICENSE.
 * Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/umath/loops_utils.h.src
 */
function float32Sum(values: Float32Array, start = 0, length = values.length): number {
  if (length < 8) {
    let sum = -0;
    for (let i = start; i < start + length; i++) sum = Math.fround(sum + values[i]);
    return sum;
  }
  if (length > 128) {
    const half = Math.floor(length / 2 / 8) * 8;
    return Math.fround(
      float32Sum(values, start, half) + float32Sum(values, start + half, length - half),
    );
  }
  const sums = values.slice(start, start + 8);
  const end = start + length - (length % 8);
  for (let i = start + 8; i < end; i += 8)
    for (let lane = 0; lane < 8; lane++) sums[lane] = Math.fround(sums[lane] + values[i + lane]);
  let sum = Math.fround(
    Math.fround(Math.fround(sums[0] + sums[1]) + Math.fround(sums[2] + sums[3])) +
      Math.fround(Math.fround(sums[4] + sums[5]) + Math.fround(sums[6] + sums[7])),
  );
  for (let i = end; i < start + length; i++) sum = Math.fround(sum + values[i]);
  return sum;
}

/** Match np.nanstd on the finite float32 aperture-flux vector. */
export function float32PopulationStd(values: Float64Array) {
  const sample = Float32Array.from(values);
  const center = Math.fround(float32Sum(sample) / sample.length);
  const squares = Float32Array.from(sample, (value) => {
    const delta = Math.fround(value - center);
    return Math.fround(delta * delta);
  });
  return Math.fround(Math.sqrt(Math.fround(float32Sum(squares) / sample.length)));
}

/** fbpca.pca(raw=False) returns centered left singular vectors, without singular values. */
export function principalComponents(
  columns: Float64Array[],
  terms: number,
  rows: number,
  warn?: (message: string) => void,
  singlePrecision = false,
) {
  const count = Math.min(terms, columns.length);
  if (count === 0)
    throw new Error("PLD PCA requires at least one component and one background regressor.");
  if (count > rows) throw new Error("PLD PCA needs at least as many cadences as components.");
  if (rows * columns.length > 8_000_000) {
    throw new Error("This PLD design matrix exceeds the browser's 8-million-value limit.");
  }
  const matrix = new Matrix(rows, columns.length);
  columns.forEach((column, col) => {
    let mean = 0;
    if (singlePrecision) {
      for (const value of column) mean = Math.fround(mean + value);
      mean = Math.fround(mean / rows);
    } else {
      for (const value of column) mean += value;
      mean /= rows;
    }
    for (let row = 0; row < rows; row++) matrix.set(row, col, column[row] - mean);
  });
  const decomposition = new SingularValueDecomposition(matrix, {
    autoTranspose: true,
    computeLeftSingularVectors: true,
    computeRightSingularVectors: false,
  });
  const singular = decomposition.diagonal;
  const precision = singlePrecision ? 2 ** -23 : Number.EPSILON;
  if (singular[count - 1] <= singular[0] * Math.max(rows, columns.length) * precision) {
    warn?.(
      "This PLD correction is sensitive to small changes in the pixel data. Review the correction before interpreting small signals.",
    );
  }
  return Array.from({ length: count }, (_, col) =>
    Float64Array.from({ length: rows }, (_, row) =>
      decomposition.leftSingularVectors.get(row, col),
    ),
  );
}

function quantile(sorted: number[], probability: number) {
  const position = (sorted.length - 1) * probability;
  const low = Math.floor(position);
  return sorted[low] + (sorted[Math.ceil(position)] - sorted[low]) * (position - low);
}

/** Equivalent to patsy.bs(x, df=..., degree=..., include_intercept=True), plus constant. */
export function splineColumns(time: Float64Array, terms: number, degree: number) {
  if (!Number.isInteger(terms) || terms < degree + 1) {
    throw new Error(`PLD spline_n_knots must be at least ${degree + 1} for degree ${degree}.`);
  }
  const sorted = Array.from(time).sort((a, b) => a - b);
  const min = sorted[0];
  const max = sorted.at(-1)!;
  if (!(max > min)) throw new Error("PLD needs observations at distinct times.");
  const inside = terms - degree - 1;
  const knots = [
    ...Array(degree + 1).fill(min),
    ...Array.from({ length: inside }, (_, i) => quantile(sorted, (i + 1) / (inside + 1))),
    ...Array(degree + 1).fill(max),
  ];
  const result = Array.from({ length: terms }, () => new Float64Array(time.length));
  for (let row = 0; row < time.length; row++) {
    const x = time[row];
    let basis = Float64Array.from({ length: knots.length - 1 }, (_, i) =>
      x >= knots[i] && x < knots[i + 1] ? 1 : 0,
    );
    if (x === max) basis[terms - 1] = 1;
    for (let d = 1; d <= degree; d++) {
      basis = Float64Array.from({ length: knots.length - d - 1 }, (_, i) => {
        const left = knots[i + d] - knots[i];
        const right = knots[i + d + 1] - knots[i + 1];
        return (
          (left ? ((x - knots[i]) / left) * basis[i] : 0) +
          (right ? ((knots[i + d + 1] - x) / right) * basis[i + 1] : 0)
        );
      });
    }
    for (let col = 0; col < terms; col++) result[col][row] = basis[col];
  }
  result.push(new Float64Array(time.length).fill(1));
  return result;
}

/** The sparse reference uses split-index midpoint knots and inclusive recursive bases. */
export function sparseSplineColumns(time: Float64Array, terms: number, degree: number) {
  if (!Number.isInteger(terms) || terms <= degree)
    throw new Error("PLD spline_n_knots must be greater than spline_degree.");
  const sortedIndices = Array.from({ length: time.length }, (_, i) => i).sort(
    (a, b) => time[a] - time[b],
  );
  const groups = terms - degree;
  const quotient = Math.floor(time.length / groups);
  const remainder = time.length % groups;
  const internal: number[] = [];
  let end = 0;
  for (let group = 0; group < groups - 1; group++) {
    end += quotient + (group < remainder ? 1 : 0);
    const index = sortedIndices[end - 1];
    internal.push((time[index] + time[index + 1]) / 2);
  }
  const min = time[sortedIndices[0]];
  const max = time[sortedIndices.at(-1)!];
  const unique = [...new Set([min, ...internal, max])].sort((a, b) => a - b);
  const knots = [
    ...Array(Math.max(0, degree - 1)).fill(min),
    ...unique,
    ...Array(degree).fill(max),
  ];
  const knot = (i: number) => knots[i < 0 ? knots.length + i : i];
  function basis(x: number, order: number, i: number): number {
    if (order === 0) return x >= knot(i) && x <= knot(i + 1) ? 1 : 0;
    const left = knot(i + order) - knot(i);
    const right = knot(i + order + 1) - knot(i + 1);
    return (
      (left ? ((x - knot(i)) / left) * basis(x, order - 1, i) : 0) +
      (right ? ((knot(i + order + 1) - x) / right) * basis(x, order - 1, i + 1) : 0)
    );
  }
  const result: Float64Array[] = [];
  for (let i = -1; i < knots.length - degree - 1; i++) {
    const column = Float64Array.from(time, (x) => basis(x, degree, i));
    if (column.some((x) => x !== 0)) result.push(column);
  }
  result.push(new Float64Array(time.length).fill(1));
  return result;
}

/** Same 100-draw, 16/84-percentile model-uncertainty estimator as RegressionCorrector. */
export function modelUncertainty(
  columns: Float64Array[],
  coefficients: number[],
  cholesky: CholeskyDecomposition,
  rows: number,
  seed?: number,
) {
  const covariance = cholesky.solve(Matrix.eye(coefficients.length));
  for (let i = 0; i < coefficients.length; i++) {
    for (let j = 0; j < i; j++) {
      const value = (covariance.get(i, j) + covariance.get(j, i)) / 2;
      covariance.set(i, j, value);
      covariance.set(j, i, value);
    }
  }
  const factor = new CholeskyDecomposition(covariance);
  if (!factor.isPositiveDefinite())
    throw new Error("PLD coefficient covariance is not positive definite.");
  const lower = factor.lowerTriangularMatrix;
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
  const samples = Array.from({ length: rows }, () => [] as number[]);
  for (let draw = 0; draw < 100; draw++) {
    const noise = Array.from({ length: coefficients.length }, normal);
    const weights = coefficients.map((value, i) => {
      for (let j = 0; j <= i; j++) value += lower.get(i, j) * noise[j];
      return value;
    });
    const model = multiplyColumns(columns, weights, rows);
    model.forEach((value, row) => {
      samples[row].push(value);
    });
  }
  return Float64Array.from(samples, (sample) => {
    sample.sort((a, b) => a - b);
    const center = quantile(sample, 0.5);
    return (
      (Math.abs(quantile(sample, 0.16) - center) + Math.abs(quantile(sample, 0.84) - center)) / 2
    );
  });
}

export function multiplyColumns(
  columns: Float64Array[],
  coefficients: ArrayLike<number>,
  rows: number,
) {
  const model = new Float64Array(rows);
  columns.forEach((column, index) => {
    const weight = coefficients[index];
    for (let row = 0; row < rows; row++) model[row] += column[row] * weight;
  });
  return model;
}

export function fitCoefficients(
  columns: Float64Array[],
  flux: Float64Array,
  errors: Float64Array,
  mask: readonly boolean[],
  priors: number[],
) {
  const count = columns.length;
  const precision = new Matrix(count, count);
  const target = Matrix.zeros(count, 1);
  for (let row = 0; row < flux.length; row++) {
    if (!mask[row]) continue;
    const weight = 1 / (errors[row] * errors[row]);
    for (let i = 0; i < count; i++) {
      const weighted = columns[i][row] * weight;
      target.set(i, 0, target.get(i, 0) + weighted * flux[row]);
      for (let j = 0; j <= i; j++) {
        precision.set(i, j, precision.get(i, j) + weighted * columns[j][row]);
      }
    }
  }
  for (let i = 0; i < count; i++) {
    precision.set(i, i, precision.get(i, i) + 1 / (priors[i] * priors[i]));
    for (let j = 0; j < i; j++) precision.set(j, i, precision.get(i, j));
  }
  const cholesky = new CholeskyDecomposition(precision);
  if (!cholesky.isPositiveDefinite()) throw new Error("PLD fit is numerically singular.");
  const coefficients = cholesky.solve(target).to1DArray();
  if (coefficients.some((value) => !Number.isFinite(value)))
    throw new Error("PLD fit is not finite.");
  return { coefficients, cholesky };
}

/** Astropy sigma_clip defaults: median, population standard deviation, maxiters=5. */
export function sigmaClip(residuals: Float64Array, mask: readonly boolean[], sigma: number) {
  const clipped = mask.map((selected) => !selected);
  for (let iteration = 0; iteration < 5; iteration++) {
    const sample = Array.from(residuals).filter((_, row) => !clipped[row]);
    const center = median(sample);
    const limit = sigma * populationStd(sample);
    let changed = false;
    residuals.forEach((value, row) => {
      if (
        !clipped[row] &&
        (!Number.isFinite(value) || value < center - limit || value > center + limit)
      ) {
        clipped[row] = true;
        changed = true;
      }
    });
    if (!changed) break;
  }
  return clipped;
}
