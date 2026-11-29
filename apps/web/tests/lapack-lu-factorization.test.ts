import { expect, test } from "bun:test";
import { Matrix, LuDecomposition } from "ml-matrix";
import { factorLu } from "../src/lib/numerics/lapack/lapack-lu-factorization";
import reference from "./fixtures/lapack-lu-reference.json";

for (const fixture of reference.cases) {
  test(`blocked recursive LU exactly matches native DGESV: ${fixture.id}`, () => {
    const result = factorLu(fixture.normal);
    expect(result.info).toBe(fixture.info);
    for (let row = 0; row < result.lu.length; row++) {
      expect(result.pivots[row]).toBe(fixture.pivots[row]);
      for (let column = 0; column < result.lu.length; column++) {
        expect(Object.is(result.lu[row][column], fixture.lu[row][column])).toBe(true);
      }
    }
  });
}

test("native LU fixtures detect the former ml-matrix arithmetic", () => {
  let different = 0;
  for (const fixture of reference.cases) {
    const factor = new LuDecomposition(new Matrix(fixture.normal));
    const lower = factor.lowerTriangularMatrix;
    const upper = factor.upperTriangularMatrix;
    for (let row = 0; row < fixture.normal.length; row++) {
      for (let column = 0; column < fixture.normal.length; column++) {
        const actual = row > column ? lower.get(row, column) : upper.get(row, column);
        different += Number(actual !== fixture.lu[row][column]);
      }
    }
  }
  expect(different).toBeGreaterThan(1000);
});

test("LU reports the first singular pivot using LAPACK's one-based info", () => {
  const result = factorLu([
    [1, 2],
    [2, 4],
  ]);
  expect(result.info).toBe(2);
  expect(result.lu.every((row) => Array.from(row).every(Number.isFinite))).toBe(true);
});

test("LU divides subnormal pivots without multiplying by an infinite reciprocal", () => {
  const tiny = Number.MIN_VALUE;
  const result = factorLu([
    [tiny, 0],
    [0, tiny],
  ]);
  expect(result.info).toBe(0);
  expect(result.lu.map((row) => Array.from(row))).toEqual([
    [tiny, 0],
    [0, tiny],
  ]);
});

test("LU factorization preserves caller-owned inputs", () => {
  const input = Object.freeze(reference.cases[0].normal.map((row) => Object.freeze([...row])));
  const result = factorLu(input);
  expect(result.info).toBe(0);
  expect(result.lu[0]).not.toBe(input[0]);
});
