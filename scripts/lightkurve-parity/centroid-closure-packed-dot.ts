/** Original contiguous DDOT arithmetic reconstructed from native instructions.
 * Experimental only. prefixLength2 describes a16-byte-aligned packed RHS;
 * prefixLength1 describes an8-byte offset from a16-byte-aligned RHS.
 */
import { fusedMultiplyAdd as fma } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
export function packedContiguousDot(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  prefixLength: 1 | 2 = 2,
): number {
  const n = a.length;
  if (n !== b.length) throw new Error("Dot dimensions differ");
  if (n < 5) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
  }
  let v0 = [a[0] * b[0], prefixLength === 2 ? a[1] * b[1] : 0];
  let v1 = [(n - prefixLength) % 2 === 0 ? a[n - 2] * b[n - 2] : 0, a[n - 1] * b[n - 1]];
  let position = prefixLength,
    remaining = n - prefixLength;
  if (remaining >= 9) {
    const v2 = [0, 0],
      v3 = [0, 0];
    while (remaining > 8) {
      for (let lane = 0; lane < 2; lane++) {
        v2[lane] = fma(a[position + lane], b[position + lane], v2[lane]);
        v3[lane] = fma(a[position + 2 + lane], b[position + 2 + lane], v3[lane]);
        v0[lane] = fma(a[position + 4 + lane], b[position + 4 + lane], v0[lane]);
        v1[lane] = fma(a[position + 6 + lane], b[position + 6 + lane], v1[lane]);
      }
      position += 8;
      remaining -= 8;
    }
    v0 = [v2[0] + v0[0], v2[1] + v0[1]];
    v1 = [v3[0] + v1[0], v3[1] + v1[1]];
  }
  if (remaining >= 5) {
    for (let lane = 0; lane < 2; lane++) {
      v0[lane] = fma(a[position + lane], b[position + lane], v0[lane]);
      v1[lane] = fma(a[position + 2 + lane], b[position + 2 + lane], v1[lane]);
    }
    position += 4;
    remaining = n - position;
  }
  if (remaining >= 3)
    for (let lane = 0; lane < 2; lane++)
      v0[lane] = fma(a[position + lane], b[position + lane], v0[lane]);
  return v1[0] + v0[0] + (v1[1] + v0[1]);
}
/** Canonical native packed64 block: both operands are independent packed values,
 * and the reference RHS buffer begins at a16-byte boundary. */
export function packedDot64(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== 64 || b.length !== 64)
    throw new Error("Packed DDOT64 requires exactly64 values per operand");
  return packedContiguousDot(a, b, 2);
}
if (import.meta.main) {
  const reference = await Bun.file(".cache/lightkurve-parity/contiguous-dot-native.json").json();
  const fails = [];
  for (const x of reference.cases) {
    const actual = packedContiguousDot(x.a, x.b);
    if (actual !== x.expected) fails.push({ id: x.id, actual, expected: x.expected });
  }
  console.log({
    cases: reference.cases.length,
    exact: reference.cases.length - fails.length,
    fails,
  });
  await Bun.write(
    ".cache/lightkurve-parity/packed-dot-disassembly-candidate.json",
    JSON.stringify(
      { cases: reference.cases.length, exact: reference.cases.length - fails.length, fails },
      null,
      2,
    ),
  );
}
