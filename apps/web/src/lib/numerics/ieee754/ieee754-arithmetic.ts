/** IEEE-754 binary64 arithmetic used to reproduce contracted native operations.
 * Original software implementation: no native library, feature, or UI dependency.
 */

const floatBits = new DataView(new ArrayBuffer(8));
const fractionMask = (1n << 52n) - 1n;
const splitFactor = 134217729; // 2^27 + 1, for a binary64 error-free product.
const normalLower = 2 ** -450;
const normalUpper = 2 ** 450;
const addendLower = 2 ** -900;
const addendUpper = 2 ** 900;

/** Round the exact a*b+c sum once, using nearest with ties to even. JavaScript's
 * ordinary a*b+c rounds twice; arm64 SciPy FITPACK contracts some updates to FMA.
 */
export function fusedMultiplyAdd(a: number, b: number, c: number): number {
  // A zero product is exact, including its sign. This also preserves IEEE
  // nonfinite behavior (for example zero*infinity is NaN).
  if (a === 0 || b === 0) return a * b + c;
  const absoluteA = Math.abs(a);
  const absoluteB = Math.abs(b);
  const absoluteC = Math.abs(c);
  if (
    absoluteA >= normalLower &&
    absoluteA <= normalUpper &&
    absoluteB >= normalLower &&
    absoluteB <= normalUpper &&
    (c === 0 || (absoluteC >= addendLower && absoluteC <= addendUpper))
  ) {
    // The conservative exponent bounds keep every error-free-transform
    // intermediate normal and finite. TwoProd represents a*b as product+error;
    // TwoSum then retains both the addend error and the final rounding error.
    const product = a * b;
    const splitA = splitFactor * a;
    const splitB = splitFactor * b;
    const highA = splitA - (splitA - a);
    const highB = splitB - (splitB - b);
    const lowA = a - highA;
    const lowB = b - highB;
    const productError = highA * highB - product + highA * lowB + lowA * highB + lowA * lowB;
    const sum = product + c;
    const sumPart = sum - product;
    const sumError = product - (sum - sumPart) + (c - sumPart);
    const remainder = productError + sumError;
    const remainderPart = remainder - productError;
    const tail = productError - (remainder - remainderPart) + (sumError - remainderPart);
    const rounded = sum + remainder;
    const roundedPart = rounded - sum;
    const roundingError = sum - (rounded - roundedPart) + (remainder - roundedPart);
    if (rounded !== 0) {
      floatBits.setFloat64(0, rounded);
      const highBits = floatBits.getUint32(0);
      let halfSpacing = 2 ** (((highBits >>> 20) & 2047) - 1023 - 53);
      // At a power of two the spacing toward zero is half the other spacing.
      // Use the smaller interval in either direction: an intentionally
      // conservative check, so no tie or uncertain rounding is guessed.
      if ((highBits & 0xfffff) === 0 && floatBits.getUint32(4) === 0) halfSpacing *= 0.5;
      if (Math.abs(roundingError) + Math.abs(tail) < halfSpacing) return rounded;
    }
  }
  // Midpoints, zero, extreme exponents, and nonfinite values take the complete
  // exact-significand path. The fast path never substitutes ordinary a*b+c.
  return exactFusedMultiplyAdd(a, b, c);
}

function exactFusedMultiplyAdd(a: number, b: number, c: number): number {
  if (![a, b, c].every(Number.isFinite)) return a * b + c;
  const split = (value: number): [bigint, number] => {
    floatBits.setFloat64(0, value);
    const bits = floatBits.getBigUint64(0);
    const exponent = Number((bits >> 52n) & 2047n);
    const unsigned = (bits & fractionMask) | (exponent ? 1n << 52n : 0n);
    return [bits >> 63n ? -unsigned : unsigned, exponent ? exponent - 1075 : -1074];
  };
  const [ma, ea] = split(a);
  const [mb, eb] = split(b);
  const [mc, ec] = split(c);
  const exponent = Math.min(ea + eb, ec);
  const total = ((ma * mb) << BigInt(ea + eb - exponent)) + (mc << BigInt(ec - exponent));
  if (!total) return a * b + c;
  const negative = total < 0n;
  const magnitude = negative ? -total : total;
  const length = magnitude.toString(2).length;
  const leadingExponent = length - 1 + exponent;
  if (leadingExponent > 1023) return negative ? -Infinity : Infinity;
  const shift = Math.max(length - 53, -1074 - exponent);
  let rounded = shift > 0 ? magnitude >> BigInt(shift) : magnitude << BigInt(-shift);
  if (shift > 0) {
    const remainder = magnitude - (rounded << BigInt(shift));
    const half = 1n << BigInt(shift - 1);
    if (remainder > half || (remainder === half && rounded & 1n)) rounded++;
  }
  const value = Number(rounded) * 2 ** (exponent + shift);
  return negative ? -value : value;
}
