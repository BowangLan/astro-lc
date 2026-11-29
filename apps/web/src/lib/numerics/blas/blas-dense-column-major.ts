/** F-column-major matrix × vector arithmetic.
 * Original numerical reconstruction of the native NumPy/Accelerate reduction
 * used by the pinned Lightkurve regression and spline model multiplication:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * NumPy BLAS layout dispatch:
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c
 *
 * `columns[column][row]` is a library-owned logical matrix contract. Shape
 * determines the native output blocking; no data-specific rules are used.
 */
import { fusedMultiplyAdd } from "../ieee754/ieee754-arithmetic";

/** Reproduce the captured native F GEMV arithmetic for at least two rows.
 * A single-row input uses a scalar fallback; native DDOT is a separate kernel
 * outside the regression/spline workflow fixtures.
 */
export function multiplyDenseColumnMajor(
  columns: readonly Float64Array[],
  coefficients: ArrayLike<number>,
  rows: number,
): Float64Array {
  const result = new Float64Array(rows);
  const width = coefficients.length;
  const optimized = rows >= 8 && rows * width >= 1024;
  let start = 0;
  for (const block of [256, 128, 64, 32, 16, 8, 4, 2, 1]) {
    const count = optimized ? Math.min(8, 256 / block) : 1;
    const lanes = new Float64Array(count);
    while (start + block <= rows) {
      for (let row = start; row < start + block; row++) {
        lanes.fill(0);
        for (let column = 0; column < width; column++) {
          const lane = column % count;
          lanes[lane] = fusedMultiplyAdd(columns[column][row], coefficients[column], lanes[lane]);
        }
        // The native vector-register tree combines opposite halves first.
        for (let half = count / 2; half >= 1; half /= 2) {
          for (let lane = 0; lane < half; lane++) lanes[lane] += lanes[lane + half];
        }
        result[row] = lanes[0];
      }
      start += block;
    }
  }
  return result;
}
