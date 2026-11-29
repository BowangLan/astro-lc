/*! Randomized centered PCA adapted from Facebook's fbpca.
 * Copyright 2014 Facebook Inc. BSD-3-Clause; see FBPCA_LICENSE.
 * https://github.com/facebookarchive/fbpca/blob/f32210ea90f14845cadb0214a3fdd0246fa50f70/fbpca.py
 * Lightkurve invokes this algorithm with n_iter=10 and l=k+2:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/designmatrix.py
 * NumPy's MT19937 recurrence and 53-bit uniform conversion (see NUMPY_LICENSE):
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/random/src/mt19937/mt19937.c
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/random/src/mt19937/mt19937.h
 * Permuted lower-factor behavior follows SciPy's LU implementation and native
 * LAPACK calls; Copyright SciPy Developers, BSD-3-Clause, see SCIPY_LICENSE:
 * https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/linalg/_decomp_lu_cython.pyx
 */
import { Matrix } from "ml-matrix";
import { pcaOrthogonalMatrix } from "./pld-pca-qr";
import { pcaSingularValueDecomposition } from "./pld-pca-svd";
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";
import { multiplyDenseMatrices } from "../../numerics/blas/blas-dense-matrix-product";
import { multiplyDenseRowMajor } from "../../numerics/blas/blas-dense-row-major";
import { multiplyDenseColumnMajor } from "../../numerics/blas/blas-dense-column-major";

/** Native storage is explicit because a vector product selects GEMV kernels.
 * The captured SciPy LU and economic QR both return C-contiguous factors.
 * The logical Matrix itself does not retain those native storage properties.
 */
export function pcaMatrixProduct(
  left: Matrix,
  right: Matrix,
  leftLayout: "C" | "F" = "C",
  rightLayout: "C" | "F" = "C",
): Matrix {
  if (left.rows === 1 && right.columns > 1) {
    const columns = right.to2DArray().map((row) => Float64Array.from(row));
    const multiply = rightLayout === "C" ? multiplyDenseColumnMajor : multiplyDenseRowMajor;
    return new Matrix([Array.from(multiply(columns, left.getRow(0), right.columns))]);
  }
  if (right.columns === 1 && left.rows > 1) {
    const columns = Array.from({ length: left.columns }, (_, column) =>
      Float64Array.from(left.getColumn(column)),
    );
    const multiply = leftLayout === "C" ? multiplyDenseRowMajor : multiplyDenseColumnMajor;
    const result = multiply(columns, right.getColumn(0), left.rows);
    return new Matrix(Array.from(result, (value) => [value]));
  }
  return new Matrix(multiplyDenseMatrices(left.to2DArray(), right.to2DArray()));
}

/** NumPy RandomState's MT19937 double uniforms, including its two-word 53-bit conversion. */
export function numpyUniformRandom(seed: number): () => number {
  const state = new Uint32Array(624);
  state[0] = seed >>> 0;
  for (let i = 1; i < state.length; i++) {
    state[i] = (Math.imul(1812433253, state[i - 1] ^ (state[i - 1] >>> 30)) + i) >>> 0;
  }
  let index = state.length;
  const next = () => {
    if (index >= state.length) {
      for (let i = 0; i < state.length; i++) {
        const bits = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7fffffff);
        state[i] = state[(i + 397) % 624] ^ (bits >>> 1) ^ (bits & 1 ? 0x9908b0df : 0);
      }
      index = 0;
    }
    let word = state[index++];
    word ^= word >>> 11;
    word ^= (word << 7) & 0x9d2c5680;
    word ^= (word << 15) & 0xefc60000;
    word ^= word >>> 18;
    return word >>> 0;
  };
  return () => ((next() >>> 5) * 67108864 + (next() >>> 6)) / 9007199254740992;
}

/** SciPy-style P*L for a tall matrix (rows >= columns), as guaranteed by fbpca's
 * randomized branch. This helper does not implement a general wide LU contract.
 */
export function permutedLower(matrix: Matrix): Matrix {
  const packed = matrix.to2DArray();
  const rows = matrix.rows;
  const columns = matrix.columns;
  const permutation = Array.from({ length: rows }, (_, row) => row);
  for (let column = 0; column < columns; column++) {
    let pivot = column;
    for (let row = column + 1; row < rows; row++) {
      if (Math.abs(packed[row][column]) > Math.abs(packed[pivot][column])) pivot = row;
    }
    [packed[column], packed[pivot]] = [packed[pivot], packed[column]];
    [permutation[column], permutation[pivot]] = [permutation[pivot], permutation[column]];
    const diagonal = packed[column][column];
    if (diagonal !== 0) {
      // SciPy's right-looking LU scales by a reciprocal for normal pivots.
      // A division per entry and left-looking dot products round differently.
      const reciprocal = 1 / diagonal;
      for (let row = column + 1; row < rows; row++) {
        packed[row][column] =
          Math.abs(diagonal) >= 2.2250738585072014e-308
            ? packed[row][column] * reciprocal
            : packed[row][column] / diagonal;
      }
    }
    for (let row = column + 1; row < rows; row++) {
      for (let trailing = column + 1; trailing < columns; trailing++) {
        packed[row][trailing] = fusedMultiplyAdd(
          -packed[row][column],
          packed[column][trailing],
          packed[row][trailing],
        );
      }
    }
  }
  const result = new Matrix(rows, columns);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      result.set(
        permutation[row],
        column,
        row > column ? packed[row][column] : Number(row === column),
      );
    }
  }
  return result;
}

/** Returns centered left singular vectors, preserving fbpca's approximation path.
 * A full SVD is not interchangeable here: after truncation the approximate PCA
 * subspace feeds higher-order products and changes the actual fitted flux.
 */
export function randomizedPca(
  matrix: Matrix,
  center: readonly number[],
  count: number,
  random: () => number,
): { vectors: Matrix; singular: number[] } {
  const rows = matrix.rows;
  const cols = matrix.columns;
  const block = count + 2;
  const ones = new Matrix(rows, 1).fill(1);
  const mean = new Matrix([Array.from(center)]);
  const svd = pcaSingularValueDecomposition;
  if (block >= rows / 1.25 || block >= cols / 1.25) {
    const centered = matrix.clone().sub(pcaMatrixProduct(ones, mean));
    const factor = svd(centered);
    return { vectors: factor.leftSingularVectors, singular: factor.diagonal };
  }
  // Keep each uncentered multiplication and centering subtraction separate,
  // matching fbpca's numerically significant order of operations.
  const apply = (right: Matrix, rightLayout: "C" | "F" = "C") =>
    pcaMatrixProduct(matrix, right).sub(
      pcaMatrixProduct(ones, pcaMatrixProduct(mean, right, "C", rightLayout)),
    );
  const adjoint = (right: Matrix) => {
    const transpose = right.transpose();
    return pcaMatrixProduct(transpose, matrix)
      .sub(pcaMatrixProduct(pcaMatrixProduct(transpose, ones, "F"), mean))
      .transpose();
  };
  const uniform = (m: number, n: number) => {
    const result = new Matrix(m, n);
    for (let row = 0; row < m; row++) {
      for (let col = 0; col < n; col++) result.set(row, col, random() * 2 - 1);
    }
    return result;
  };
  let q: Matrix;
  if (rows >= cols) {
    q = permutedLower(apply(uniform(cols, block)));
    for (let iteration = 0; iteration < 10; iteration++) {
      q = permutedLower(adjoint(q));
      q = apply(q);
      q = iteration < 9 ? permutedLower(q) : pcaOrthogonalMatrix(q);
    }
    const transpose = q.transpose();
    const compressed = pcaMatrixProduct(transpose, matrix).sub(
      pcaMatrixProduct(pcaMatrixProduct(transpose, ones, "F"), mean),
    );
    const factor = svd(compressed);
    return { vectors: pcaMatrixProduct(q, factor.leftSingularVectors), singular: factor.diagonal };
  }
  const start = uniform(block, rows);
  q = permutedLower(
    pcaMatrixProduct(start, matrix)
      .sub(pcaMatrixProduct(pcaMatrixProduct(start, ones, "C"), mean))
      .transpose(),
  );
  for (let iteration = 0; iteration < 10; iteration++) {
    q = permutedLower(apply(q));
    q = adjoint(q);
    q = iteration < 9 ? permutedLower(q) : pcaOrthogonalMatrix(q);
  }
  const factor = svd(apply(q));
  return { vectors: factor.leftSingularVectors, singular: factor.diagonal };
}
