/*! Dense LU adapted from LAPACK's blocked DGETRF and recursive DGETRF2.
 * Copyright (c) 1992-2023 The University of Tennessee and The University of
 * Tennessee Research Foundation; 2000-2023 The University of California Berkeley;
 * 2006-2023 The University of Colorado Denver. BSD-3-Clause; see LAPACK_LICENSE.
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgetrf.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgetrf2.f
 * The panel size and BLAS arithmetic reproduce the measured native DGESV path.
 */
import { schurComplementUpdate } from "../blas/blas-schur-complement";
import { solveUnitLowerPanel } from "./lapack-panel-trsm";
import type { LuFactorization } from "./lapack-lu-types";

/** Pivoted LU of a square logical row-major matrix; the input is never mutated. */
export function factorLu(matrix: readonly ArrayLike<number>[]): LuFactorization {
  const size = matrix.length;
  if (matrix.some((row) => row.length !== size)) {
    throw new Error("LU factorization requires a square matrix.");
  }
  const lu = matrix.map((row) => Float64Array.from(row));
  const pivots = new Int32Array(size);
  let info = 0;

  const triangular = (start: number, end: number, last: number) => {
    if (end >= last) return;
    const result = solveUnitLowerPanel(
      lu.slice(start, end).map((row) => row.subarray(start, end)),
      lu.slice(start, end).map((row) => row.subarray(end, last)),
    );
    for (let row = start; row < end; row++) lu[row].set(result[row - start], end);
  };
  const update = (start: number, middle: number, end: number) => {
    if (middle >= size || middle >= end) return;
    const result = schurComplementUpdate(
      lu.slice(middle).map((row) => row.subarray(start, middle)),
      lu.slice(start, middle).map((row) => row.subarray(middle, end)),
      lu.slice(middle).map((row) => row.subarray(middle, end)),
    );
    for (let row = middle; row < size; row++) lu[row].set(result[row - middle], middle);
  };
  const recurse = (start: number, end: number): void => {
    if (end - start === 1) {
      const column = start;
      let pivot = column;
      for (let row = column + 1; row < size; row++) {
        if (Math.abs(lu[row][column]) > Math.abs(lu[pivot][column])) pivot = row;
      }
      pivots[column] = pivot;
      // Swapping complete rows is equivalent to the staged DLASWP calls: no
      // arithmetic touches the other columns before those permutations apply.
      [lu[pivot], lu[column]] = [lu[column], lu[pivot]];
      const diagonal = lu[column][column];
      if (diagonal === 0) {
        if (info === 0) info = column + 1;
      } else {
        const inverse = 1 / diagonal;
        for (let row = column + 1; row < size; row++) {
          lu[row][column] =
            Math.abs(diagonal) >= 2 ** -1022
              ? lu[row][column] * inverse
              : lu[row][column] / diagonal;
        }
      }
      return;
    }
    const middle = start + Math.floor((end - start) / 2);
    recurse(start, middle);
    triangular(start, middle, end);
    update(start, middle, end);
    recurse(middle, end);
  };
  for (let start = 0; start < size; start += 64) {
    const end = Math.min(size, start + 64);
    recurse(start, end);
    triangular(start, end, size);
    update(start, end, size);
  }
  return { lu, pivots, info };
}
