import { expect, test } from "bun:test";
import {
  pcaBidiagonalFactor,
  pcaBidiagonalOrthogonal,
  pcaGenerateReflector,
} from "../src/lib/correctors/pldcorrector/pld-pca-bidiagonal-factorization";
import reference from "./fixtures/pca-bidiagonal-factor-reference.json";

const exact = (actual: any, expected: any): boolean =>
  Array.isArray(expected)
    ? expected.length === actual.length &&
      expected.every((value: any, index: number) => exact(actual[index], value))
    : actual === expected;

for (const fixture of reference.cases) {
  test(`bidiagonal reduction and Q/Pᵀ exactly match native: ${fixture.id}`, () => {
    const result = pcaBidiagonalFactor(fixture.input);
    expect(result).not.toBeNull();
    for (const key of ["packed", "diagonal", "offdiagonal", "tauq", "taup"] as const)
      expect(exact(result![key], fixture[key])).toBe(true);
    const vectors = pcaBidiagonalOrthogonal(result!.packed, result!.tauq, result!.taup);
    expect(exact(vectors.leftOrthogonal, fixture.leftOrthogonal)).toBe(true);
    expect(exact(vectors.rightOrthogonalTranspose, fixture.rightOrthogonalTranspose)).toBe(true);
  });
}

test("DLARFG preserves native signed-zero behavior", () => {
  for (const row of reference.zeroSignReflectors) {
    const result = pcaGenerateReflector(row.alpha, row.tail, row.increment === 1);
    expect(Object.is(result.alpha, row.expectedAlpha)).toBe(true);
    expect(Object.is(result.tau, row.expectedTau)).toBe(true);
    expect(result.tail.every((value, index) => Object.is(value, row.expectedTail[index]))).toBe(
      true,
    );
  }
});

test("bidiagonal reduction preserves caller-owned input", () => {
  const input = reference.cases[0].input.map((row) => Float64Array.from(row));
  pcaBidiagonalFactor(input);
  expect(input.map((row) => Array.from(row))).toEqual(reference.cases[0].input);
});

test("bidiagonal reduction reports unsupported inputs for the SVD fallback", () => {
  expect(pcaBidiagonalFactor([])).toBeNull();
  expect(pcaBidiagonalFactor([[1, 2], [3]])).toBeNull();
  expect(pcaBidiagonalFactor([[NaN]])).toBeNull();
  expect(pcaBidiagonalFactor([[2 ** -401]])).toBeNull();
  expect(pcaBidiagonalFactor(Array.from({ length: 26 }, () => new Float64Array(26)))).toBeNull();
});
