/*! Unit-lower triangular panel solve adapted from LAPACK's DTRSM contract.
 * Copyright (c) 1992-2023 The University of Tennessee and The University of
 * Tennessee Research Foundation; 2000-2023 The University of California Berkeley;
 * 2006-2023 The University of Colorado Denver. BSD-3-Clause; see LAPACK_LICENSE.
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/BLAS/SRC/dtrsm.f
 * Native small-panel arithmetic is an original measured reconstruction.
 */
import { fusedMultiplyAdd as fma } from "../ieee754/ieee754-arithmetic";
import { schurComplementUpdate } from "../blas/blas-schur-complement";
export function solveUnitLowerPanel(
  lower: readonly ArrayLike<number>[],
  rhs: readonly ArrayLike<number>[],
): Float64Array[] {
  const size = lower.length;
  const width = rhs[0]?.length ?? 0;
  if (
    size > 64 ||
    rhs.length !== size ||
    lower.some((row) => row.length !== size) ||
    rhs.some((row) => row.length !== width)
  ) {
    throw new Error(
      "Unit-lower LU panels must be square, at most 64 rows, with matching RHS rows.",
    );
  }
  if (size === 0) return [];
  const x: Float64Array[] = rhs.map((row) => Float64Array.from(row));
  const m = x.length,
    n = x[0].length;
  if (m >= 64 && n < 8) {
    for (let start = 0; start < m; start += 32) {
      const end = Math.min(m, start + 32);
      const solved = solveUnitLowerPanel(
        lower.slice(start, end).map((row) => Array.from(row).slice(start, end)),
        x.slice(start, end),
      );
      for (let i = start; i < end; i++) x[i] = solved[i - start];
      if (end < m) {
        const updated = schurComplementUpdate(
          lower.slice(end).map((row) => Array.from(row).slice(start, end)),
          x.slice(start, end),
          x.slice(end),
        );
        for (let i = end; i < m; i++) x[i] = updated[i - end];
      }
    }
    return x;
  }
  if (m >= 24 && n >= 8) {
    for (let k = 0; k < m; k++)
      for (let i = k + 1; i < m; i++)
        for (let j = 0; j < n; j++) x[i][j] = fma(-lower[i][k], x[k][j], x[i][j]);
    return x;
  }
  let start = 0;
  const prefix = m % 4;
  while (start < m) {
    const count = start === 0 && prefix ? prefix : 4,
      end = start + count;
    for (let i = start; i < end; i++)
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let k = 0; k < start; k++) sum = fma(lower[i][k], x[k][j], sum);
        x[i][j] -= sum;
      }
    for (let j = 0; j < n; j++) {
      if (count === 2) x[start + 1][j] -= lower[start + 1][start] * x[start][j];
      else if (count === 3) {
        x[start + 1][j] -= lower[start + 1][start] * x[start][j];
        const last = lower[start + 2][start + 1] * x[start + 1][j];
        x[start + 2][j] -= fma(lower[start + 2][start], x[start][j], last);
      } else if (count === 4) {
        for (let k = start; k < end; k++)
          for (let i = k + 1; i < end; i++) x[i][j] = fma(-lower[i][k], x[k][j], x[i][j]);
      }
    }
    start = end;
  }
  return x;
}
