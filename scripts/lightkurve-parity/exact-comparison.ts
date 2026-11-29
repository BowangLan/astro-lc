export type JsonNumber = number | "NaN" | "+Infinity" | "-Infinity";

export function decodeNumber(value: JsonNumber): number {
  if (value === "NaN") return NaN;
  if (value === "+Infinity") return Infinity;
  if (value === "-Infinity") return -Infinity;
  return value;
}

/** Exact numerical equality, with corresponding NaNs treated as matching missing
 * observations. No rounding, normalization, rescaling, or numerical tolerance.
 * Signed zero is numerically equal; infinities must match their signs.
 */
export function compareExact(actual: ArrayLike<number>, expected: readonly JsonNumber[]) {
  let mismatches = Math.abs(actual.length - expected.length);
  let maxAbsoluteError = 0;
  let finitePairs = 0;
  let squaredError = 0;
  let firstMismatch: {
    index: number;
    actual: JsonNumber | null;
    expected: JsonNumber | null;
  } | null = null;
  const encode = (value: number | undefined): JsonNumber | null =>
    value === undefined
      ? null
      : Number.isNaN(value)
        ? "NaN"
        : value === Infinity
          ? "+Infinity"
          : value === -Infinity
            ? "-Infinity"
            : value;
  for (let i = 0; i < Math.max(actual.length, expected.length); i++) {
    const a = i < actual.length ? actual[i] : undefined;
    const b = i < expected.length ? decodeNumber(expected[i]) : undefined;
    const equal =
      a !== undefined && b !== undefined && (a === b || (Number.isNaN(a) && Number.isNaN(b)));
    if (!equal) {
      if (i < Math.min(actual.length, expected.length)) mismatches++;
      firstMismatch ??= { index: i, actual: encode(a), expected: encode(b) };
    }
    if (a !== undefined && b !== undefined && Number.isFinite(a) && Number.isFinite(b)) {
      const error = Math.abs(a - b);
      maxAbsoluteError = Math.max(maxAbsoluteError, error);
      squaredError += error * error;
      finitePairs++;
    }
  }
  return {
    exact: mismatches === 0,
    actualLength: actual.length,
    expectedLength: expected.length,
    mismatches,
    firstMismatch,
    finitePairs,
    maxAbsoluteError: finitePairs ? maxAbsoluteError : null,
    rmse: finitePairs ? Math.sqrt(squaredError / finitePairs) : null,
  };
}
