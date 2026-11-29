/** Schur complement update C - A*B for dense LU panels.
 * Original numerical reconstruction of native BLAS contraction and reduction.
 * NumPy BLAS dispatch at the reference revision:
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c
 * No native code, reference outputs, or target-specific values are embedded.
 */
import { fusedMultiplyAdd } from "../ieee754/ieee754-arithmetic";

export function schurComplementUpdate(
  left: readonly ArrayLike<number>[],
  right: readonly ArrayLike<number>[],
  initial: readonly ArrayLike<number>[],
): Float64Array[] {
  const rows = left.length;
  const inner = right.length;
  const width = right[0].length;
  const large = rows * width * inner >= 3072 && rows >= 8 && width >= 6;
  const vectorLanes = new Int32Array(rows);
  if (rows >= 8 && rows * inner >= 1024) {
    let start = 0;
    for (const block of [256, 128, 64, 32, 16, 8, 4, 2, 1])
      while (start + block <= rows) {
        vectorLanes.fill(Math.min(8, 256 / block), start, start + block);
        start += block;
      }
  }
  return initial.map((row, i) =>
    Float64Array.from(row, (value, j) => {
      if (large) {
        let sum = value;
        for (let k = 0; k < inner; k++) sum = fusedMultiplyAdd(-left[i][k], right[k][j], sum);
        return sum;
      }
      if (j === width - 1 && width % 2 && vectorLanes[i]) {
        const sums = new Float64Array(vectorLanes[i]);
        sums[0] = value;
        for (let k = 0; k < inner; k++)
          sums[k % sums.length] = fusedMultiplyAdd(-left[i][k], right[k][j], sums[k % sums.length]);
        for (let half = sums.length / 2; half >= 1; half /= 2)
          for (let lane = 0; lane < half; lane++) sums[lane] += sums[lane + half];
        return sums[0];
      }
      if (i < rows - (rows % 4) && j < width - (width % 2)) {
        let low = 0;
        let high = 0;
        const pairedEnd = inner - (inner % 2);
        for (let k = 0; k < pairedEnd; k += 2) {
          low = fusedMultiplyAdd(left[i][k], right[k][j], low);
          high = fusedMultiplyAdd(left[i][k + 1], right[k + 1][j], high);
        }
        let sum = low + high;
        if (pairedEnd < inner) sum = fusedMultiplyAdd(left[i][pairedEnd], right[pairedEnd][j], sum);
        return value - sum;
      }
      let sum = 0;
      for (let k = 0; k < inner; k++) sum = fusedMultiplyAdd(left[i][k], right[k][j], sum);
      return value - sum;
    }),
  );
}
