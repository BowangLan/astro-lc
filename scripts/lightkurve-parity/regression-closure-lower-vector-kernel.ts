/** Pure experimental reconstruction of the one-RHS unit-lower native solve. */
import { fusedMultiplyAdd as fma } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
import { solveUnitLowerPanel } from "../../apps/web/src/lib/numerics/lapack/lapack-panel-trsm";
import { packedContiguousDot } from "./centroid-closure-packed-dot";

export function solveLowerVector(
  lower: readonly ArrayLike<number>[],
  input: ArrayLike<number>,
): Float64Array {
  const size = input.length,
    result = Float64Array.from(input);
  const diagonal = (start: number, count: number) => {
    const solved = solveUnitLowerPanel(
      lower
        .slice(start, start + count)
        .map((row) => Float64Array.from({ length: count }, (_, k) => row[start + k])),
      Array.from(result.subarray(start, start + count), (v) => [v]),
    );
    for (let i = 0; i < count; i++) result[start + i] = solved[i][0];
  };
  if (size < 64) {
    diagonal(0, size);
    return result;
  }
  for (let start = 0; start < size; start += 64) {
    const end = Math.min(start + 64, size),
      count = end - start;
    if (count > 32 && count < 64) {
      diagonal(start, 32);
      const middle = start + 32;
      for (let row = middle; row < end; row++) {
        let sum = 0;
        for (let k = start; k < middle; k++) sum = fma(lower[row][k], result[k], sum);
        result[row] -= sum;
      }
      diagonal(middle, count - 32);
    } else diagonal(start, count);
    const bulk = size - ((size - end) % 8);
    for (let row = end; row < size; row++) {
      if (row < bulk) {
        for (let k = start; k < end; k++) result[row] = fma(-lower[row][k], result[k], result[row]);
      } else {
        const left = Float64Array.from({ length: count }, (_, k) => lower[row][start + k]);
        result[row] -= packedContiguousDot(left, result.subarray(start, end));
      }
    }
  }
  return result;
}
if (import.meta.main) {
  const x = await Bun.file(".cache/lightkurve-parity/regression-triangular-native.json").json();
  const bad = [];
  for (const c of x.cases) {
    const y = solveLowerVector(c.lu, c.permuted);
    let different = 0;
    for (let i = 0; i < y.length; i++) different += Number(y[i] !== c.lowerExpected[i]);
    if (different) bad.push({ id: c.id, n: c.n, different });
  }
  console.log("Lowerportable", x.cases.length, x.cases.length - bad.length, bad);
}
