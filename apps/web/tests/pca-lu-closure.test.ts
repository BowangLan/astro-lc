import { expect, test } from "bun:test";
import { Matrix, LuDecomposition } from "ml-matrix";
import { permutedLower } from "../src/lib/correctors/pldcorrector/pld-pca";
import reference from "./fixtures/pca-lu-closure-reference.json";

for (const fixture of reference.cases) {
  test(`PCA permuted L exactly matches native factorization: ${fixture.id}`, () => {
    const actual = permutedLower(new Matrix(fixture.input)).to2DArray();
    for (let row = 0; row < actual.length; row++) {
      for (let column = 0; column < actual[row].length; column++) {
        expect(Object.is(actual[row][column], fixture.expected[row][column])).toBe(true);
      }
    }
  });
}

test("native PCA LU fixtures detect the former ml-matrix factorization", () => {
  let different = 0;
  for (const fixture of reference.cases) {
    const factor = new LuDecomposition(new Matrix(fixture.input));
    const lower = factor.lowerTriangularMatrix.to2DArray();
    const permutation = factor.pivotPermutationVector;
    for (let row = 0; row < lower.length; row++) {
      for (let column = 0; column < lower[row].length; column++) {
        different += Number(
          !Object.is(lower[row][column], fixture.expected[permutation[row]][column]),
        );
      }
    }
  }
  expect(different).toBeGreaterThan(1000);
});
