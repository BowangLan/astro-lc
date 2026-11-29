/*! Householder QR adapted from LAPACK; BSD-3-Clause, see LAPACK_LICENSE.
 * Copyright (c) 1992-2023 The University of Tennessee and The University of
 * Tennessee Research Foundation; 2000-2023 The University of California Berkeley;
 * 2006-2023 The University of Colorado Denver. See the upstream license.
 * Sources pinned to LAPACK 3.12.1:
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgeqr2.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlarfg.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlarf.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dorg2r.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlapy2.f
 * Accelerate's norm reduction and contraction order are original numerical
 * reconstructions from independent native controls, without embedded outputs.
 */
import { Matrix, QrDecomposition } from "ml-matrix";
import { multiplyDenseRowMajor } from "../../numerics/blas/blas-dense-row-major";
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";

const normalMinimum = 2 ** -400;
const normalMaximum = 2 ** 400;
const supportedValue = (value: number) =>
  Number.isFinite(value) &&
  (value === 0 || (Math.abs(value) >= normalMinimum && Math.abs(value) <= normalMaximum));

/** Native long-vector DNRM2 schedule; callers guard the exponent range. */
export function pcaReflectorNorm(values: Float64Array): number {
  const sums = new Float64Array(4);
  const end = values.length - (values.length % 4);
  for (let i = 0; i < end; i++) {
    const lane = i & 3;
    sums[lane] = fusedMultiplyAdd(values[i], values[i], sums[lane]);
  }
  const remaining = values.length - end;
  if (remaining === 3) {
    sums[0] = fusedMultiplyAdd(values[end], values[end], sums[0]);
    sums[1] = fusedMultiplyAdd(values[end + 1], values[end + 1], sums[1]);
    sums[3] = fusedMultiplyAdd(values[end + 2], values[end + 2], sums[3]);
  } else if (remaining === 2) {
    sums[2] = fusedMultiplyAdd(values[end], values[end], sums[2]);
    sums[3] = fusedMultiplyAdd(values[end + 1], values[end + 1], sums[3]);
  } else if (remaining === 1) {
    sums[3] = fusedMultiplyAdd(values[end], values[end], sums[3]);
  }
  return Math.sqrt(sums[0] + sums[2] + (sums[1] + sums[3]));
}

/** Transposed GEMV used by DLARF, including its single-output small kernel. */
function reflectorProducts(
  matrix: number[][],
  rowStart: number,
  columnStart: number,
  vector: Float64Array,
): Float64Array {
  const width = matrix[0].length - columnStart;
  if (width !== 1) {
    const columns = matrix.slice(rowStart).map((row) => Float64Array.from(row.slice(columnStart)));
    return multiplyDenseRowMajor(columns, vector, width);
  }
  // NumPy dispatches a one-row dot to DDOT, whereas DLARF calls GEMV directly.
  // Preserve GEMV's two-lane 256-column blocks without changing the shape.
  let result = 0;
  for (let start = 0; start < vector.length; start += 256) {
    const end = Math.min(start + 256, vector.length);
    const length = end - start;
    let low = 0;
    let high = 0;
    if (length < 4) {
      for (let i = start; i < end; i++) low += matrix[rowStart + i][columnStart] * vector[i];
    } else {
      const contractedEnd = end - (length % 2 === 0 ? 2 : 1);
      for (let i = start; i < contractedEnd; i += 2) {
        low = fusedMultiplyAdd(matrix[rowStart + i][columnStart], vector[i], low);
        high = fusedMultiplyAdd(matrix[rowStart + i + 1][columnStart], vector[i + 1], high);
      }
      if (length % 2 === 0) low += matrix[rowStart + end - 2][columnStart] * vector[end - 2];
      high += matrix[rowStart + end - 1][columnStart] * vector[end - 1];
    }
    result += low + high;
  }
  return Float64Array.of(result);
}

function applyReflector(matrix: number[][], start: number, tau: number): void {
  if (tau === 0 || start + 1 === matrix[0].length) return;
  const vector = Float64Array.from(matrix.slice(start), (row) => row[start]);
  const work = reflectorProducts(matrix, start, start + 1, vector);
  for (let row = start; row < matrix.length; row++) {
    // Scaling the reflector before contraction is numerically significant.
    const scaled = matrix[row][start] * -tau;
    for (let column = start + 1; column < matrix[0].length; column++) {
      matrix[row][column] = fusedMultiplyAdd(scaled, work[column - start - 1], matrix[row][column]);
    }
  }
}

export function pcaQrFactorization(input: Matrix) {
  const rows = input.rows;
  const columns = input.columns;
  // Native small norms and extreme exponent scaling use separate kernels.
  // Retain the established QR implementation outside the measured exact domain.
  if (rows - columns < 64) return null;
  const matrix = input.to2DArray();
  if (!matrix.every((row) => row.every(supportedValue))) return null;
  const tau = new Float64Array(columns);
  for (let column = 0; column < columns; column++) {
    const tail = Float64Array.from(matrix.slice(column + 1), (row) => row[column]);
    if (!tail.every(supportedValue)) return null;
    const norm = pcaReflectorNorm(tail);
    const alpha = matrix[column][column];
    if (!supportedValue(alpha)) return null;
    let beta = alpha;
    if (norm !== 0) {
      const large = Math.max(Math.abs(alpha), norm);
      const small = Math.min(Math.abs(alpha), norm);
      const magnitude = large * Math.sqrt(1 + (small / large) ** 2);
      beta = alpha < 0 ? magnitude : -magnitude;
      tau[column] = (beta - alpha) / beta;
      const inverse = 1 / (alpha - beta);
      for (let row = column + 1; row < rows; row++) matrix[row][column] *= inverse;
    }
    matrix[column][column] = 1;
    applyReflector(matrix, column, tau[column]);
    matrix[column][column] = beta;
  }
  const packed = matrix.map((row) => row.slice());
  for (let column = columns - 1; column >= 0; column--) {
    matrix[column][column] = 1;
    applyReflector(matrix, column, tau[column]);
    for (let row = column + 1; row < rows; row++) matrix[row][column] *= -tau[column];
    matrix[column][column] = 1 - tau[column];
    for (let row = 0; row < column; row++) matrix[row][column] = 0;
  }
  return { packed, tau, orthogonal: new Matrix(matrix) };
}

/** Economic Q for fbpca's final orthogonalization.
 * Native bit equivalence is validated for long, moderate finite reflectors.
 * Other shapes/ranges retain ml-matrix QR without a native bit-match claim.
 */
export function pcaOrthogonalMatrix(input: Matrix): Matrix {
  return pcaQrFactorization(input)?.orthogonal ?? new QrDecomposition(input).orthogonalMatrix;
}
