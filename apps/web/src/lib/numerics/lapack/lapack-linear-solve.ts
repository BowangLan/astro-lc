/*! Dense real single-RHS solve adapted from LAPACK DGESV/DGETRS.
 * Copyright (c) 1992-2023 The University of Tennessee and The University of
 * Tennessee Research Foundation; 2000-2023 The University of California Berkeley;
 * 2006-2023 The University of Colorado Denver. BSD-3-Clause; see LAPACK_LICENSE.
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesv.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgetrs.f
 */
import { factorLu } from "./lapack-lu-factorization";
import { solveLowerVector, solveUpperVector } from "./lapack-triangular-solves";
import type { LuFactorization } from "./lapack-lu-types";

/** Solve with already-computed packed factors, without mutating either input. */
export function solveLuFactors(factor: LuFactorization, target: ArrayLike<number>): Float64Array {
  const size = factor.lu.length;
  if (
    target.length !== size ||
    factor.pivots.length !== size ||
    factor.lu.some((row) => row.length !== size)
  ) {
    throw new Error("LU factors and target dimensions must agree.");
  }
  if (factor.info !== 0) throw new Error(`Singular matrix (zero pivot ${factor.info}).`);
  if (size === 0) return new Float64Array(0);
  const permuted = Float64Array.from(target);
  for (let row = 0; row < size; row++) {
    const pivot = factor.pivots[row];
    [permuted[row], permuted[pivot]] = [permuted[pivot], permuted[row]];
  }
  return solveUpperVector(factor.lu, solveLowerVector(factor.lu, permuted));
}

/** Pivoted binary64 solve of a square logical matrix and one target vector. */
export function solveDenseLinearSystem(
  matrix: readonly ArrayLike<number>[],
  target: ArrayLike<number>,
): Float64Array {
  if (matrix.length !== target.length) throw new Error("Matrix and target dimensions must agree.");
  return solveLuFactors(factorLu(matrix), target);
}
