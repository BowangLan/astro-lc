/** Dense matrix × matrix arithmetic used by randomized centered PCA.
 * Original reconstruction of the native NumPy/Accelerate DGEMM accumulation.
 * fbpca's matrix products are pinned by the Lightkurve reference revision:
 * https://github.com/facebookarchive/fbpca/blob/f32210ea90f14845cadb0214a3fdd0246fa50f70/fbpca.py
 * NumPy's BLAS dispatch:
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c
 *
 * The rows are a library-owned logical matrix contract, independently of the
 * original C/F storage layout. Each output follows increasing inner dimension
 * with one fused accumulator. Vector products use their separate GEMV kernels.
 */
import { fusedMultiplyAdd } from "../ieee754/ieee754-arithmetic";

export function multiplyDenseMatrices(
  leftRows: readonly ArrayLike<number>[],
  rightRows: readonly ArrayLike<number>[],
): Float64Array[] {
  const inner = rightRows.length;
  const width = inner === 0 ? 0 : rightRows[0].length;
  if (
    leftRows.some((row) => row.length !== inner) ||
    rightRows.some((row) => row.length !== width)
  ) {
    throw new Error("Dense matrix product dimensions must agree.");
  }
  return leftRows.map((left) => {
    const result = new Float64Array(width);
    for (let index = 0; index < inner; index++) {
      const right = rightRows[index];
      for (let column = 0; column < width; column++) {
        result[column] = fusedMultiplyAdd(left[index], right[column], result[column]);
      }
    }
    return result;
  });
}
