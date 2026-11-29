/*! Small bidiagonal reduction adapted from LAPACK, BSD-3-Clause; see LAPACK_LICENSE.
 * Copyright (c) 1992-2025 The University of Tennessee and The University of
 * Tennessee Research Foundation; The University of California Berkeley;
 * The University of Colorado Denver; and NAG Ltd.
 * The pinned oracle uses the unblocked DLARF-based reduction in LAPACK 3.9.1:
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dgebd2.f
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dlarfg.f
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dlarf.f
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dorgbr.f
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dorg2r.f
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dorgl2.f
 * Native norm/GEMV/DGER association is an original scalar reconstruction from
 * independent Accelerate $NEWLAPACK controls, without embedded reference values.
 */
import { fusedMultiplyAdd as fma } from "../../numerics/ieee754/ieee754-arithmetic";
import { pcaReflectorNorm } from "./pld-pca-qr";
import { multiplyDenseRowMajor } from "../../numerics/blas/blas-dense-row-major";
import { multiplyDenseColumnMajor } from "../../numerics/blas/blas-dense-column-major";

export type PcaBidiagonalFactorization = {
  packed: number[][];
  diagonal: number[];
  offdiagonal: number[];
  tauq: number[];
  taup: number[];
};

const supportedReflectorValue = (value: number) =>
  Number.isFinite(value) &&
  (value === 0 || (Math.abs(value) >= 2 ** -400 && Math.abs(value) <= 2 ** 400));

export function pcaStridedReflectorNorm(vector: ArrayLike<number>) {
  let low = 0,
    high = 0;
  for (let i = 0; i < vector.length; i++)
    if (i % 2) high = fma(vector[i], vector[i], high);
    else low = fma(vector[i], vector[i], low);
  return Math.sqrt(low + high);
}

export function pcaGenerateReflector(alpha: number, tail: ArrayLike<number>, contiguous: boolean) {
  const values = Float64Array.from(tail),
    norm = contiguous ? pcaReflectorNorm(values) : pcaStridedReflectorNorm(values);
  let beta = alpha,
    tau = 0;
  if (norm !== 0) {
    const large = Math.max(Math.abs(alpha), norm),
      small = Math.min(Math.abs(alpha), norm);
    const magnitude = large * Math.sqrt(1 + (small / large) ** 2);
    // The native DLARFG comparison treats -0 as nonnegative here.
    beta = alpha < 0 ? magnitude : -magnitude;
    tau = (beta - alpha) / beta;
    const inverse = 1 / (alpha - beta);
    for (let i = 0; i < values.length; i++) values[i] *= inverse;
  }
  return { alpha: beta, tau, tail: Array.from(values), norm };
}

function singleTransposeProduct(matrix: number[][], vector: Float64Array) {
  const width = vector.length;
  let result = 0;
  for (let start = 0; start < width; start += 256) {
    const end = Math.min(width, start + 256),
      length = end - start;
    let low = 0,
      high = 0;
    if (length < 4) for (let i = start; i < end; i++) low += matrix[i][0] * vector[i];
    else {
      const contractedEnd = end - (length % 2 === 0 ? 2 : 1);
      for (let i = start; i < contractedEnd; i += 2) {
        low = fma(matrix[i][0], vector[i], low);
        high = fma(matrix[i + 1][0], vector[i + 1], high);
      }
      if (length % 2 === 0) low += matrix[end - 2][0] * vector[end - 2];
      high += matrix[end - 1][0] * vector[end - 1];
    }
    result += low + high;
  }
  return Float64Array.of(result);
}

export function pcaApplyReflector(
  input: number[][],
  vectorInput: ArrayLike<number>,
  tau: number,
  side: "L" | "R",
) {
  const matrix = input.map((row) => row.slice());
  if (tau === 0 || !matrix.length || !matrix[0].length) return matrix;
  let lastVector = vectorInput.length;
  while (lastVector > 0 && vectorInput[lastVector - 1] === 0) lastVector--;
  let lastC = side === "L" ? matrix[0].length : matrix.length;
  if (side === "L")
    while (lastC > 0 && !matrix.slice(0, lastVector).some((row) => row[lastC - 1] !== 0)) lastC--;
  else
    while (lastC > 0 && !matrix[lastC - 1].slice(0, lastVector).some((value) => value !== 0))
      lastC--;
  if (!lastVector || !lastC) return matrix;
  const vector = Float64Array.from({ length: lastVector }, (_, i) => vectorInput[i]);
  const active =
    side === "L"
      ? matrix.slice(0, lastVector).map((row) => row.slice(0, lastC))
      : matrix.slice(0, lastC).map((row) => row.slice(0, lastVector));
  const work =
    side === "L"
      ? lastC === 1
        ? singleTransposeProduct(active, vector)
        : multiplyDenseRowMajor(
            active.map((row) => Float64Array.from(row)),
            vector,
            lastC,
          )
      : multiplyDenseColumnMajor(
          Array.from({ length: lastVector }, (_, column) =>
            Float64Array.from(active, (row) => row[column]),
          ),
          vector,
          lastC,
        );
  for (let row = 0; row < active.length; row++) {
    const scaled = -tau * (side === "L" ? vector[row] : work[row]);
    for (let column = 0; column < active[0].length; column++)
      matrix[row][column] = fma(
        scaled,
        side === "L" ? work[column] : vector[column],
        matrix[row][column],
      );
  }
  return matrix;
}

function factorBidiagonal(input: readonly ArrayLike<number>[]) {
  const a = input.map((row) => Array.from(row)),
    m = a.length,
    n = a[0].length,
    size = Math.min(m, n);
  const diagonal = Array(size).fill(0),
    offdiagonal = Array(Math.max(0, size - 1)).fill(0),
    tauq = Array(size).fill(0),
    taup = Array(size).fill(0);
  const reflector = (row: number, column: number, vertical: boolean) => {
    const tail = vertical ? a.slice(row + 1).map((r) => r[column]) : a[row].slice(column + 1);
    if (!supportedReflectorValue(a[row][column]) || !tail.every(supportedReflectorValue))
      return null;
    const result = pcaGenerateReflector(a[row][column], tail, vertical || m === 1);
    a[row][column] = result.alpha;
    result.tail.forEach((value, i) => {
      if (vertical) a[row + 1 + i][column] = value;
      else a[row][column + 1 + i] = value;
    });
    return result.tau;
  };
  const apply = (
    row: number,
    column: number,
    vrow: number,
    vcolumn: number,
    vertical: boolean,
    tau: number,
  ) => {
    const vector = vertical ? a.slice(vrow).map((r) => r[vcolumn]) : a[vrow].slice(vcolumn);
    const result = pcaApplyReflector(
      a.slice(row).map((r) => r.slice(column)),
      vector,
      tau,
      vertical ? "L" : "R",
    );
    result.forEach((r, i) => r.forEach((value, j) => (a[row + i][column + j] = value)));
  };
  if (m >= n)
    for (let i = 0; i < size; i++) {
      const q = reflector(i, i, true);
      if (q === null) return null;
      tauq[i] = q;
      diagonal[i] = a[i][i];
      a[i][i] = 1;
      if (i < n - 1) apply(i, i + 1, i, i, true, tauq[i]);
      a[i][i] = diagonal[i];
      if (i < n - 1) {
        const p = reflector(i, i + 1, false);
        if (p === null) return null;
        taup[i] = p;
        offdiagonal[i] = a[i][i + 1];
        a[i][i + 1] = 1;
        apply(i + 1, i + 1, i, i + 1, false, taup[i]);
        a[i][i + 1] = offdiagonal[i];
      }
    }
  else
    for (let i = 0; i < size; i++) {
      const p = reflector(i, i, false);
      if (p === null) return null;
      taup[i] = p;
      diagonal[i] = a[i][i];
      a[i][i] = 1;
      if (i < m - 1) apply(i + 1, i, i, i, false, taup[i]);
      a[i][i] = diagonal[i];
      if (i < m - 1) {
        const q = reflector(i + 1, i, true);
        if (q === null) return null;
        tauq[i] = q;
        offdiagonal[i] = a[i + 1][i];
        a[i + 1][i] = 1;
        apply(i + 1, i + 1, i + 1, i, true, tauq[i]);
        a[i + 1][i] = offdiagonal[i];
      }
    }
  return { packed: a, diagonal, offdiagonal, tauq, taup };
}

/** Unblocked DORGBR Q and P-transpose, retaining DORG2R/DORGL2 order. */
export function pcaBidiagonalOrthogonal(packed: number[][], tauq: number[], taup: number[]) {
  const m = packed.length,
    n = packed[0].length,
    size = Math.min(m, n);
  const orgqr = (a: number[][], tau: number[]) => {
    const rows = a.length,
      columns = a[0]?.length ?? 0;
    for (let column = columns - 1; column >= 0; column--) {
      a[column][column] = 1;
      if (column < columns - 1) {
        const vector = a.slice(column).map((row) => row[column]);
        const result = pcaApplyReflector(
          a.slice(column).map((row) => row.slice(column + 1)),
          vector,
          tau[column],
          "L",
        );
        result.forEach((row, i) => row.forEach((v, j) => (a[column + i][column + 1 + j] = v)));
      }
      for (let row = column + 1; row < rows; row++) a[row][column] *= -tau[column];
      a[column][column] = 1 - tau[column];
      for (let row = 0; row < column; row++) a[row][column] = 0;
    }
    return a;
  };
  const orglq = (a: number[][], tau: number[]) => {
    const rows = a.length,
      columns = a[0]?.length ?? 0;
    for (let row = rows - 1; row >= 0; row--) {
      if (row < columns - 1) {
        if (row < rows - 1) {
          a[row][row] = 1;
          const result = pcaApplyReflector(
            a.slice(row + 1).map((r) => r.slice(row)),
            a[row].slice(row),
            tau[row],
            "R",
          );
          result.forEach((r, i) => r.forEach((v, j) => (a[row + 1 + i][row + j] = v)));
        }
        for (let column = row + 1; column < columns; column++) a[row][column] *= -tau[row];
      }
      a[row][row] = 1 - tau[row];
      for (let column = 0; column < row; column++) a[row][column] = 0;
    }
    return a;
  };
  let leftOrthogonal = packed.map((row) => row.slice(0, size));
  let rightOrthogonalTranspose = packed.slice(0, size).map((row) => row.slice());
  if (m >= n) leftOrthogonal = orgqr(leftOrthogonal, tauq);
  else {
    for (let column = m - 1; column >= 1; column--) {
      leftOrthogonal[0][column] = 0;
      for (let row = column + 1; row < m; row++)
        leftOrthogonal[row][column] = leftOrthogonal[row][column - 1];
    }
    leftOrthogonal[0][0] = 1;
    for (let row = 1; row < m; row++) leftOrthogonal[row][0] = 0;
    if (m > 1)
      orgqr(
        leftOrthogonal.slice(1).map((row) => row.slice(1)),
        tauq.slice(0, m - 1),
      ).forEach((row, i) => row.forEach((v, j) => (leftOrthogonal[i + 1][j + 1] = v)));
  }
  if (m < n) rightOrthogonalTranspose = orglq(rightOrthogonalTranspose, taup);
  else {
    rightOrthogonalTranspose[0][0] = 1;
    for (let row = 1; row < n; row++) rightOrthogonalTranspose[row][0] = 0;
    for (let column = 1; column < n; column++) {
      for (let row = column - 1; row >= 1; row--)
        rightOrthogonalTranspose[row][column] = rightOrthogonalTranspose[row - 1][column];
      rightOrthogonalTranspose[0][column] = 0;
    }
    if (n > 1)
      orglq(
        rightOrthogonalTranspose.slice(1).map((row) => row.slice(1)),
        taup.slice(0, n - 1),
      ).forEach((row, i) => row.forEach((v, j) => (rightOrthogonalTranspose[i + 1][j + 1] = v)));
  }
  return { leftOrthogonal, rightOrthogonalTranspose };
}

/** Native-compatible unblocked DGEBRD within the measured small-minimum domain.
 * The caller retains its established SVD for unsupported shapes/ranges.
 */
export function pcaBidiagonalFactor(
  input: readonly ArrayLike<number>[],
): PcaBidiagonalFactorization | null {
  const rows = input.length,
    columns = input[0]?.length ?? 0;
  if (rows < 1 || columns < 1 || rows > 512 || columns > 512 || Math.min(rows, columns) > 25)
    return null;
  for (const row of input) {
    if (row.length !== columns) return null;
    for (let i = 0; i < row.length; i++) if (!supportedReflectorValue(row[i])) return null;
  }
  return factorBidiagonal(input);
}
