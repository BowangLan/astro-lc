/** Canonical packed 64-value DDOT arithmetic.
 * Original reconstruction of native arm64 Accelerate's instruction order.
 * The reference operands are contiguous binary64 buffers with a 16-byte-aligned
 * RHS. This describes the native packed operation, independently of JavaScript
 * physical addresses. No native code, target values, or corrected outputs are
 * embedded here. NumPy's BLAS dispatch at the reference revision:
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c
 */
import { fusedMultiplyAdd } from "../ieee754/ieee754-arithmetic";

/** Dot product of exactly 64 independently packed values per operand.
 * Separately rounded prefix/tail products seed the native SIMD accumulators;
 * replacing them with zero-seeded cyclic lanes changes the returned bits.
 */
export function packedDot64(left: ArrayLike<number>, right: ArrayLike<number>): number {
  if (left.length !== 64 || right.length !== 64) {
    throw new Error("Packed DDOT64 requires exactly 64 values per operand.");
  }
  let prefixLow = left[0] * right[0];
  let prefixHigh = left[1] * right[1];
  let tailLow = left[62] * right[62];
  let tailHigh = left[63] * right[63];
  let earlyLow = 0;
  let earlyHigh = 0;
  let middleLow = 0;
  let middleHigh = 0;
  for (let offset = 2; offset < 58; offset += 8) {
    earlyLow = fusedMultiplyAdd(left[offset], right[offset], earlyLow);
    earlyHigh = fusedMultiplyAdd(left[offset + 1], right[offset + 1], earlyHigh);
    middleLow = fusedMultiplyAdd(left[offset + 2], right[offset + 2], middleLow);
    middleHigh = fusedMultiplyAdd(left[offset + 3], right[offset + 3], middleHigh);
    prefixLow = fusedMultiplyAdd(left[offset + 4], right[offset + 4], prefixLow);
    prefixHigh = fusedMultiplyAdd(left[offset + 5], right[offset + 5], prefixHigh);
    tailLow = fusedMultiplyAdd(left[offset + 6], right[offset + 6], tailLow);
    tailHigh = fusedMultiplyAdd(left[offset + 7], right[offset + 7], tailHigh);
  }
  prefixLow = earlyLow + prefixLow;
  prefixHigh = earlyHigh + prefixHigh;
  tailLow = middleLow + tailLow;
  tailHigh = middleHigh + tailHigh;
  prefixLow = fusedMultiplyAdd(left[58], right[58], prefixLow);
  prefixHigh = fusedMultiplyAdd(left[59], right[59], prefixHigh);
  tailLow = fusedMultiplyAdd(left[60], right[60], tailLow);
  tailHigh = fusedMultiplyAdd(left[61], right[61], tailHigh);
  return tailLow + prefixLow + (tailHigh + prefixHigh);
}
