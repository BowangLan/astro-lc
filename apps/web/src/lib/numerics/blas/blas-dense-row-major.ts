/** C-row-major model matrix × vector arithmetic.
 * Original numerical reconstruction of the native NumPy/Accelerate reduction
 * used by the pinned Lightkurve regression model multiplication:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 *
 * `columns[column][row]` is a library-owned logical matrix contract; callers
 * choose this helper when the native matrix is C contiguous. Shape selects
 * native kernels, independently of the matrix values. The strict independent
 * and real-workflow evidence lives in docs/lightkurve-dense-gemv-closure.json.
 * NumPy BLAS dispatch at the captured native revision:
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c
 * No native code or target-specific values are embedded here.
 */
import { fusedMultiplyAdd } from "../ieee754/ieee754-arithmetic";

/** Preserve the native C GEMV accumulation for matrices with at least two rows.
 * A single row uses a mathematically correct scalar fallback; native DDOT has a
 * separate reduction, outside the captured corrector-model workflow domain.
 */
export function multiplyDenseRowMajor(
  columns: readonly Float64Array[],
  coefficients: ArrayLike<number>,
  rows: number,
): Float64Array {
  const result = new Float64Array(rows);
  const width = coefficients.length;
  if (rows === 1) {
    let sum = 0;
    for (let column = 0; column < width; column++) {
      sum += columns[column][0] * coefficients[column];
    }
    result[0] = sum;
    return result;
  }

  if (rows >= 8 && rows * width >= 1024) {
    const lanes = new Float64Array(32);
    for (let row = 0; row < rows; row++) {
      lanes.fill(0);
      for (let column = 0; column < width; column++) {
        const lane = column & 31;
        lanes[lane] = fusedMultiplyAdd(columns[column][row], coefficients[column], lanes[lane]);
      }
      // Cross-halving stops at four lanes; the final horizontal sum is linear.
      // Neither an adjacent-pair tree nor reducing all lanes into one is equal.
      for (let half = 16; half >= 4; half /= 2) {
        for (let lane = 0; lane < half; lane++) lanes[lane] += lanes[lane + half];
      }
      result[row] = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
    return result;
  }

  for (let row = 0; row < rows; row++) {
    let sum = 0;
    for (let start = 0; start < width; start += 256) {
      const end = Math.min(start + 256, width);
      const length = end - start;
      let low = 0;
      let high = 0;
      if (length < 4) {
        for (let column = start; column < end; column++) {
          low += columns[column][row] * coefficients[column];
        }
      } else {
        const contractedEnd = end - (length % 2 === 0 ? 2 : 1);
        for (let column = start; column < contractedEnd; column += 2) {
          low = fusedMultiplyAdd(columns[column][row], coefficients[column], low);
          high = fusedMultiplyAdd(columns[column + 1][row], coefficients[column + 1], high);
        }
        // Native scalar tails round each product before adding it to a lane.
        // The odd tail belongs to the high lane, including the 6×9 SAP kernel.
        if (length % 2 === 0) {
          low += columns[end - 2][row] * coefficients[end - 2];
        }
        high += columns[end - 1][row] * coefficients[end - 1];
      }
      sum += low + high;
    }
    result[row] = sum;
  }
  return result;
}
