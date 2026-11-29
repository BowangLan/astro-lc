/*! Economic Householder LQ adapted from LAPACK; BSD-3-Clause, see LAPACK_LICENSE.
 * Copyright (c) 1992-2023 The University of Tennessee and The University of
 * Tennessee Research Foundation; 2000-2023 The University of California Berkeley;
 * 2006-2023 The University of Colorado Denver. See the upstream license.
 * Sources pinned to LAPACK 3.12.1:
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgelq2.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dorgl2.f
 * Reference arithmetic uses column-major storage: row reflector tails have a
 * nonunit increment. The helpers retain that numerical layout contract.
 */
import { pcaApplyReflector, pcaGenerateReflector } from "./pld-pca-bidiagonal-factorization";

export interface PcaLqFactorization {
  packed: number[][];
  tau: number[];
  orthogonal: number[][];
}

/** Economic LQ for the finite, moderate, small-rank PCA domain. */
export function pcaLqFactorization(input: readonly ArrayLike<number>[]): PcaLqFactorization | null {
  const rows = input.length;
  const columns = input[0]?.length ?? 0;
  if (rows < 2 || rows > 25 || columns < rows || columns > 512) return null;
  for (const row of input) {
    if (row.length !== columns) return null;
    for (let column = 0; column < columns; column++) {
      const value = row[column];
      const magnitude = Math.abs(value);
      if (
        !Number.isFinite(value) ||
        (value !== 0 && (magnitude < 2 ** -400 || magnitude > 2 ** 400))
      )
        return null;
    }
  }
  const matrix = input.map((row) => Array.from(row));
  const tau: number[] = [];
  for (let i = 0; i < rows; i++) {
    for (const value of matrix[i].slice(i)) {
      const magnitude = Math.abs(value);
      if (
        !Number.isFinite(value) ||
        (value !== 0 && (magnitude < 2 ** -400 || magnitude > 2 ** 400))
      )
        return null;
    }
    const reflector = pcaGenerateReflector(matrix[i][i], matrix[i].slice(i + 1), false);
    tau.push(reflector.tau);
    matrix[i][i] = reflector.alpha;
    reflector.tail.forEach((value, j) => (matrix[i][i + 1 + j] = value));
    if (i + 1 < rows) {
      const result = pcaApplyReflector(
        matrix.slice(i + 1).map((row) => row.slice(i)),
        [1, ...reflector.tail],
        reflector.tau,
        "R",
      );
      result.forEach((row, j) => row.forEach((value, k) => (matrix[i + 1 + j][i + k] = value)));
    }
  }
  const packed = matrix.map((row) => row.slice());
  for (let i = rows - 1; i >= 0; i--) {
    if (i < columns - 1) {
      if (i < rows - 1) {
        matrix[i][i] = 1;
        const result = pcaApplyReflector(
          matrix.slice(i + 1).map((row) => row.slice(i)),
          matrix[i].slice(i),
          tau[i],
          "R",
        );
        result.forEach((row, j) => row.forEach((value, k) => (matrix[i + 1 + j][i + k] = value)));
      }
      for (let j = i + 1; j < columns; j++) matrix[i][j] *= -tau[i];
    }
    matrix[i][i] = 1 - tau[i];
    for (let j = 0; j < i; j++) matrix[i][j] = 0;
  }
  return { packed, tau, orthogonal: matrix };
}
