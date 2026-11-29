/*! Single-RHS triangular solves adapted from LAPACK DGETRS.
 * Copyright (c) 1992-2023 The University of Tennessee and The University of
 * Tennessee Research Foundation; 2000-2023 The University of California Berkeley;
 * 2006-2023 The University of Colorado Denver. BSD-3-Clause; see LAPACK_LICENSE.
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgetrs.f
 * The blocked BLAS arithmetic is an original reconstruction of the measured
 * native solve, validated on identical factors and independent inputs.
 * `matrix[row][column]` is the library-owned logical packed-LU contract.
 */
import { fusedMultiplyAdd as fma } from "../ieee754/ieee754-arithmetic";
import { packedDot64 } from "../blas/blas-packed-dot";
import { solveUnitLowerPanel } from "./lapack-panel-trsm";

export function solveLowerVector(
  lower: readonly ArrayLike<number>[],
  input: ArrayLike<number>,
): Float64Array {
  const size = input.length,
    result = Float64Array.from(input);
  const diagonal = (start: number, count: number) => {
    const solved = solveUnitLowerPanel(
      lower
        .slice(start, start + count)
        .map((row) => Float64Array.from({ length: count }, (_, k) => row[start + k])),
      Array.from(result.subarray(start, start + count), (v) => [v]),
    );
    for (let i = 0; i < count; i++) result[start + i] = solved[i][0];
  };
  if (size < 64) {
    diagonal(0, size);
    return result;
  }
  for (let start = 0; start < size; start += 64) {
    const end = Math.min(start + 64, size),
      count = end - start;
    if (count > 32 && count < 64) {
      diagonal(start, 32);
      const middle = start + 32;
      for (let row = middle; row < end; row++) {
        let sum = 0;
        for (let k = start; k < middle; k++) sum = fma(lower[row][k], result[k], sum);
        result[row] -= sum;
      }
      diagonal(middle, count - 32);
    } else diagonal(start, count);
    const bulk = size - ((size - end) % 8);
    for (let row = end; row < size; row++) {
      if (row < bulk) {
        for (let k = start; k < end; k++) result[row] = fma(-lower[row][k], result[k], result[row]);
      } else {
        const left = Float64Array.from({ length: count }, (_, k) => lower[row][start + k]);
        result[row] -= packedDot64(left, result.subarray(start, end));
      }
    }
  }
  return result;
}

function solveUpperBlock(a: readonly ArrayLike<number>[], rhs: ArrayLike<number>): Float64Array {
  const x = Float64Array.from(rhs),
    n = x.length;
  if (n >= 64) throw new Error("Small upper kernel requires fewer than 64 rows.");
  const prefix = n % 4;
  if (prefix) {
    x[n - 1] *= 1 / a[n - 1][n - 1];
    if (prefix >= 2) x[n - 2] = (x[n - 2] - a[n - 2][n - 1] * x[n - 1]) * (1 / a[n - 2][n - 2]);
    if (prefix === 3)
      x[n - 3] =
        (x[n - 3] - fma(a[n - 3][n - 1], x[n - 1], a[n - 3][n - 2] * x[n - 2])) *
        (1 / a[n - 3][n - 3]);
  }
  for (let end = n - prefix; end > 0; end -= 4) {
    const start = end - 4;
    for (let row = start; row < end; row++) {
      let sum = 0;
      for (let col = end; col < n; col++) sum = fma(a[row][col], x[col], sum);
      x[row] -= sum;
    }
    for (let row = end - 1; row >= start; row--) {
      for (let col = end - 1; col > row; col--) x[row] = fma(-a[row][col], x[col], x[row]);
      x[row] *= 1 / a[row][row];
    }
  }
  return x;
}

function eightSeed(a: ArrayLike<number>, x: ArrayLike<number>, initial: number) {
  const s = new Float64Array(8);
  s[0] = initial;
  for (let k = 0; k < a.length; k++) s[k % 8] = fma(-a[k], x[k], s[k % 8]);
  for (let half = 4; half >= 1; half /= 2) for (let j = 0; j < half; j++) s[j] += s[j + half];
  return s[0];
}

export function solveUpperVector(
  a: readonly ArrayLike<number>[],
  rhs: ArrayLike<number>,
): Float64Array {
  const n = rhs.length;
  if (n < 64) return solveUpperBlock(a, rhs);
  const result = Float64Array.from(rhs),
    tail = n % 8,
    remainder = n % 64;
  function solveRange(start: number, end: number) {
    const local = a
      .slice(start, end)
      .map((row) => Float64Array.from(Array.from(row).slice(start, end)));
    const solved = solveUpperBlock(local, result.slice(start, end));
    result.set(solved, start);
  }
  let end = n;
  while (end >= 64) {
    const start = end - 64,
      mid = end - 32;
    solveRange(mid, end);
    for (let row = start; row < mid; row++)
      result[row] = eightSeed(
        Array.from(a[row]).slice(mid, end),
        result.slice(mid, end),
        result[row],
      );
    solveRange(start, mid);
    const solved = result.slice(start, end);
    for (let row = 0; row < start; row++) {
      const weights = Float64Array.from(Array.from(a[row]).slice(start, end));
      if (row >= remainder - tail && row < remainder) result[row] -= packedDot64(weights, solved);
      else for (let k = 0; k < 64; k++) result[row] = fma(-weights[k], solved[k], result[row]);
    }
    end = start;
  }
  if (end > 32) {
    const split = end - 32;
    solveRange(split, end);
    const solved = result.slice(split, end);
    for (let row = 0; row < split; row++) {
      const weights = Float64Array.from(Array.from(a[row]).slice(split, end));
      let dot = 0;
      for (let k = 0; k < 32; k++) dot = fma(weights[k], solved[k], dot);
      result[row] -= dot;
    }
    end = split;
  }
  if (end) solveRange(0, end);
  return result;
}
