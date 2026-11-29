/*! Small-rank economic SVD adapted from LAPACK; BSD-3-Clause, see LAPACK_LICENSE.
 * Copyright (c) 1992-2025 The University of Tennessee and The University of
 * Tennessee Research Foundation; The University of California Berkeley;
 * The University of Colorado Denver; and NAG Ltd.
 * Sources pinned to LAPACK 3.12.1:
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesdd.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dormbr.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dorm2r.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dorml2.f
 * SciPy's economic output-buffer layout, BSD-3-Clause; see SCIPY_LICENSE:
 * https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/linalg/src/_linalg_svd.hh
 * Native alignment is a deterministic numerical layout contract. JavaScript
 * buffer addresses and captured input/output values never select arithmetic.
 */
import { Matrix } from "ml-matrix";
import { multiplyFortranMatrices } from "../../numerics/blas/blas-fortran-matrix-product";
import { pcaApplyReflector, pcaBidiagonalFactor } from "./pld-pca-bidiagonal-factorization";
import { pcaSmallBidiagonalSvd } from "./pld-pca-bidiagonal-svd";
import { pcaLqFactorization } from "./pld-pca-lq";
import { pcaQrFactorization } from "./pld-pca-qr";

interface PcaGeneralSvdResult {
  leftSingularVectors: Matrix;
  rightSingularVectors: Matrix;
  diagonal: number[];
}

/** Apply DORMBR's unblocked reflector sequence to the bidiagonal vectors. */
function accumulateBidiagonalVectors(
  packed: number[][],
  tauq: number[],
  taup: number[],
  left: number[][],
  rightTranspose: number[][],
) {
  const rows = packed.length;
  const columns = packed[0].length;
  const size = Math.min(rows, columns);
  const upper = rows >= columns;
  const u = Array.from({ length: rows }, (_, row) =>
    Array.from({ length: size }, (_, column) => left[row]?.[column] ?? 0),
  );
  const vt = rightTranspose.map((row) =>
    Array.from({ length: columns }, (_, column) => row[column] ?? 0),
  );
  for (let i = (upper ? size : size - 1) - 1; i >= 0; i--) {
    const start = upper ? i : i + 1;
    const vector = [1, ...packed.slice(start + 1).map((row) => row[i])];
    const result = pcaApplyReflector(u.slice(start), vector, tauq[i], "L");
    result.forEach((row, j) => (u[start + j] = row));
  }
  for (let i = (upper ? size - 1 : size) - 1; i >= 0; i--) {
    const start = upper ? i + 1 : i;
    const vector = [1, ...packed[i].slice(start + 1)];
    const result = pcaApplyReflector(
      vt.map((row) => row.slice(start)),
      vector,
      taup[i],
      "R",
    );
    result.forEach((row, j) => row.forEach((value, k) => (vt[j][start + k] = value)));
  }
  return { u, vt };
}

/** DGESDD/JOBZ=S workspace with native NB=32, for the measured rank<=25 domain. */
function economicWorkspace(rows: number, columns: number, fast: boolean): number {
  const size = Math.min(rows, columns);
  const bidiagonalWorkspace = 3 * size * size + 7 * size;
  return fast
    ? size * size + Math.max(67 * size, bidiagonalWorkspace)
    : Math.max(3 * size + 32 * (rows + columns), bidiagonalWorkspace);
}

/** Portable DGESDD composition for moderate finite matrices with smaller dimension 3..25.
 * Unsupported shape/exponent/QR domains return null for the existing fallback.
 */
export function pcaGeneralSingularValueDecomposition(input: Matrix): PcaGeneralSvdResult | null {
  const rows = input.rows;
  const columns = input.columns;
  const size = Math.min(rows, columns);
  if (size < 3 || size > 25 || Math.max(rows, columns) > 512) return null;
  const threshold = Math.floor((size * 11) / 6);
  const route =
    rows >= columns && rows >= threshold
      ? "qr"
      : columns > rows && columns >= threshold
        ? "lq"
        : "direct";
  const values = input.to2DArray();
  const qr = route === "qr" ? pcaQrFactorization(input) : null;
  const lq = route === "lq" ? pcaLqFactorization(values) : null;
  if ((route === "qr" && !qr) || (route === "lq" && !lq)) return null;
  const reduction = qr ?? lq;
  const triangular = reduction
    ? Array.from({ length: size }, (_, row) =>
        Array.from({ length: size }, (_, column) =>
          (route === "qr" ? row <= column : row >= column) ? reduction.packed[row][column] : 0,
        ),
      )
    : values;
  const factor = pcaBidiagonalFactor(triangular);
  if (!factor) return null;
  // SciPy allocates [workspace | input-F | economic-U | economic-Vt] in one
  // aligned buffer. This descriptor reproduces its native DROT prologue.
  const workspace = economicWorkspace(rows, columns, route !== "direct");
  const uOffset = workspace + rows * columns;
  const vtOffset = uOffset + rows * size;
  const leaf = pcaSmallBidiagonalSvd(
    factor.diagonal,
    factor.offdiagonal,
    triangular.length >= triangular[0].length ? "U" : "L",
    {
      leftAlignment: uOffset % 2 === 0 ? 0 : 8,
      rightAlignment: vtOffset % 2 === 0 ? 0 : 8,
      leftLeadingDimension: rows,
    },
  );
  if (!leaf || leaf.info !== 0) return null;
  let { u, vt } = accumulateBidiagonalVectors(
    factor.packed,
    factor.tauq,
    factor.taup,
    leaf.left,
    leaf.rightTranspose,
  );
  if (qr) u = multiplyFortranMatrices(qr.orthogonal.to2DArray(), u).map((row) => Array.from(row));
  if (lq) vt = multiplyFortranMatrices(vt, lq.orthogonal).map((row) => Array.from(row));
  return {
    leftSingularVectors: new Matrix(u),
    rightSingularVectors: new Matrix(vt).transpose(),
    diagonal: leaf.diagonal,
  };
}
