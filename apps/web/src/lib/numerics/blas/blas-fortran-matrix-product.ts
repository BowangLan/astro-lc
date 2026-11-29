/*! Binary64 Fortran-output matrix multiplication for native SVD composition.
 * DGEMM semantics: LAPACK/BLAS, BSD-3-Clause; see ../lapack/LAPACK_LICENSE.
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/BLAS/SRC/dgemm.f
 * The native reduction schedules are an independent numerical reconstruction.
 * The contract is logical rows, regardless of the caller's physical storage.
 */
import { fusedMultiplyAdd } from "../ieee754/ieee754-arithmetic";
import { multiplyDenseColumnMajor } from "./blas-dense-column-major";

/** Reproduce the captured positive-alpha/zero-beta SVD matrix-product domain.
 * Exact coverage and independent boundary controls are documented in
 * docs/lightkurve-positive-fortran-gemm-closure.md. Other shapes retain a
 * mathematically valid binary64 product without a universal native-bit claim.
 */
export function multiplyFortranMatrices(
  leftRows: readonly ArrayLike<number>[],
  rightRows: readonly ArrayLike<number>[],
): Float64Array[] {
  const rows = leftRows.length;
  const inner = rightRows.length;
  const width = inner === 0 ? 0 : rightRows[0].length;
  if (
    leftRows.some((row) => row.length !== inner) ||
    rightRows.some((row) => row.length !== width)
  ) {
    throw new Error("Fortran matrix product dimensions must agree.");
  }
  const minimum = Math.min(rows, width);
  const large = minimum >= 4 && rows * width * inner >= (minimum < 8 ? 6400 : 3072);
  const vectorColumn =
    !large && width % 2 !== 0 && rows >= 8 && rows * inner >= 1024
      ? multiplyDenseColumnMajor(
          Array.from({ length: inner }, (_, k) => Float64Array.from(leftRows, (row) => row[k])),
          Float64Array.from(rightRows, (row) => row[width - 1]),
          rows,
        )
      : null;
  return leftRows.map((left, row) =>
    Float64Array.from({ length: width }, (_, column) => {
      if (large) {
        let sum = 0;
        for (let k = 0; k < inner; k++) sum = fusedMultiplyAdd(left[k], rightRows[k][column], sum);
        return sum;
      }
      if (vectorColumn && column === width - 1) return vectorColumn[row];
      if (row < rows - (rows % 4) && column < width - (width % 2)) {
        let low = 0;
        let high = 0;
        const pairedEnd = inner - (inner % 2);
        for (let k = 0; k < pairedEnd; k += 2) {
          low = fusedMultiplyAdd(left[k], rightRows[k][column], low);
          high = fusedMultiplyAdd(left[k + 1], rightRows[k + 1][column], high);
        }
        let sum = low + high;
        if (pairedEnd < inner)
          sum = fusedMultiplyAdd(left[pairedEnd], rightRows[pairedEnd][column], sum);
        return sum;
      }
      let sum = 0;
      for (let k = 0; k < inner; k++) sum = fusedMultiplyAdd(left[k], rightRows[k][column], sum);
      return sum;
    }),
  );
}
