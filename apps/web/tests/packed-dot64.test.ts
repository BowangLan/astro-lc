import { expect, test } from "bun:test";
import { packedDot64 } from "../src/lib/numerics/blas/blas-packed-dot";
import { fusedMultiplyAdd } from "../src/lib/numerics/ieee754/ieee754-arithmetic";
import reference from "./fixtures/packed-dot64-reference.json";

for (const group of ["normal", "positive", "cancellation", "scaled"]) {
  test(`packed DDOT64 exactly matches native arithmetic: ${group}`, () => {
    for (const fixture of reference.cases.filter((row) => row.id.startsWith(`${group}-`))) {
      expect(Object.is(packedDot64(fixture.left, fixture.right), fixture.expected)).toBe(true);
    }
  });
}

test("native packed64 fixtures reject ordinary eight-lane FMA reduction", () => {
  let different = 0;
  for (const fixture of reference.cases) {
    const sums = new Float64Array(8);
    for (let i = 0; i < 64; i++) {
      sums[i % 8] = fusedMultiplyAdd(fixture.left[i], fixture.right[i], sums[i % 8]);
    }
    for (let half = 4; half >= 1; half /= 2) {
      for (let i = 0; i < half; i++) sums[i] += sums[i + half];
    }
    different += Number(!Object.is(sums[0], fixture.expected));
  }
  expect(different).toBeGreaterThan(0);
});

test("packed DDOT64 requires a complete block", () => {
  expect(() => packedDot64(new Float64Array(63), new Float64Array(64))).toThrow();
});
