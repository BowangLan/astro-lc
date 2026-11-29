/*! Economic PCA SVD adapted from LAPACK, BSD-3-Clause; see LAPACK_LICENSE.
 * Copyright (c) 1992-2025 The University of Tennessee and The University of
 * Tennessee Research Foundation; The University of California Berkeley;
 * The University of Colorado Denver; and NAG Ltd.
 * Sources pinned to LAPACK 3.12.1:
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesdd.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasv2.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dbdsqr.f
 * Native FMA contractions and column-major rank-two multiplication are original
 * reconstructions from independent controls, without reference-array lookup.
 */
import { Matrix, SingularValueDecomposition } from "ml-matrix";
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";
import { pcaQrFactorization } from "./pld-pca-qr";
import { pcaGeneralSingularValueDecomposition } from "./pld-pca-general-svd";
import { pcaTriangularSvd } from "./pld-pca-bidiagonal-svd";

type PcaSvdResult = {
  leftSingularVectors: Matrix;
  rightSingularVectors: Matrix;
  diagonal: number[];
};

const copySign = (magnitude: number, sign: number) =>
  Math.abs(magnitude) * (sign < 0 || Object.is(sign, -0) ? -1 : 1);

/** DBDSQR's two-value split test and signed-vector ordering. Its convergence
 * threshold is part of the upstream algorithm; parity comparisons remain exact.
 */
export function pcaBidiagonalSvd(f: number, g: number, h: number) {
  const fa = Math.abs(f),
    ha = Math.abs(h),
    ga = Math.abs(g);
  const epsilon = Number.EPSILON / 2;
  const tolerance = Math.max(10, Math.min(100, epsilon ** -0.125)) * epsilon;
  const minimum = Math.min(fa, ha * (fa / (fa + ga))) / Math.sqrt(2);
  const threshold = Math.max(tolerance * minimum, 24 * 2 ** -1022);
  if (ga <= threshold) {
    const left = [
      [1, 0],
      [0, 1],
    ];
    const rightTranspose = [
      [copySign(1, f), copySign(0, f)],
      [copySign(0, h), copySign(1, h)],
    ];
    const singular = [fa, ha];
    if (fa < ha) {
      [singular[0], singular[1]] = [singular[1], singular[0]];
      for (const row of left) [row[0], row[1]] = [row[1], row[0]];
      [rightTranspose[0], rightTranspose[1]] = [rightTranspose[1], rightTranspose[0]];
    }
    return { left, rightTranspose, singular };
  }
  const { minimumSingular, maximumSingular, csl, snl, csr, snr } = pcaTriangularSvd(f, g, h);
  const maximumSign = copySign(1, maximumSingular),
    minimumSign = copySign(1, minimumSingular);
  return {
    left: [
      [csl, -snl],
      [snl, csl],
    ],
    rightTranspose: [
      [csr * maximumSign, snr * maximumSign],
      [-snr * minimumSign, csr * minimumSign],
    ],
    singular: [Math.abs(maximumSingular), Math.abs(minimumSingular)],
  };
}

/** Native-compatible DGESDD path for long, nondegenerate two-column inputs.
 * QR's moderate finite domain is shared. Other supported small-rank shapes use the general portable DGESDD path.
 * Unsupported shapes and degenerate factors retain the established fallback.
 */
export function pcaSingularValueDecomposition(input: Matrix): PcaSvdResult {
  if (input.columns === 2) {
    const factor = pcaQrFactorization(input);
    if (factor) {
      const f = factor.packed[0][0],
        g = factor.packed[0][1],
        h = factor.packed[1][1];
      if ([f, g, h].every(Number.isFinite) && f !== 0 && h !== 0) {
        const { left, rightTranspose, singular } = pcaBidiagonalSvd(f, g, h);
        const q = factor.orthogonal;
        const u = new Matrix(input.rows, 2);
        const pairedEnd = input.rows - (input.rows % 4);
        for (let row = 0; row < input.rows; row++) {
          const first = q.get(row, 0),
            second = q.get(row, 1);
          // Native column-major DGEMM keeps separately-rounded products for
          // four-row blocks and contracted updates for its final 1–3 rows.
          for (let column = 0; column < 2; column++)
            u.set(
              row,
              column,
              row < pairedEnd
                ? first * left[0][column] + second * left[1][column]
                : fusedMultiplyAdd(second, left[1][column], first * left[0][column]),
            );
        }
        return {
          leftSingularVectors: u,
          rightSingularVectors: new Matrix(rightTranspose).transpose(),
          diagonal: singular,
        };
      }
    }
  }
  const general = pcaGeneralSingularValueDecomposition(input);
  if (general) return general;
  return new SingularValueDecomposition(input, {
    autoTranspose: true,
    computeLeftSingularVectors: true,
    computeRightSingularVectors: true,
  });
}
