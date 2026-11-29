import { expect, test } from "bun:test";
import { Matrix, QrDecomposition } from "ml-matrix";
import { pcaOrthogonalMatrix } from "../src/lib/correctors/pldcorrector/pld-pca-qr";
import reference from "./fixtures/pca-qr-closure-reference.json";

for (const fixture of reference.cases) {
  test(`PCA QR exactly matches native Householder arithmetic: ${fixture.id}`, () => {
    const actual = pcaOrthogonalMatrix(new Matrix(fixture.input)).to2DArray();
    for (let row = 0; row < actual.length; row++) {
      for (let column = 0; column < actual[row].length; column++) {
        expect(Object.is(actual[row][column], fixture.expected[row][column])).toBe(true);
      }
    }
  });
}

test("native QR fixtures detect the former Householder implementation", () => {
  let different = 0;
  for (const fixture of reference.cases) {
    const actual = new QrDecomposition(new Matrix(fixture.input)).orthogonalMatrix.to2DArray();
    for (let row = 0; row < actual.length; row++) {
      for (let column = 0; column < actual[row].length; column++) {
        different += Number(!Object.is(actual[row][column], fixture.expected[row][column]));
      }
    }
  }
  expect(different).toBeGreaterThan(1000);
});

test("PCA QR retains the established small-input fallback", () => {
  const input = new Matrix([
    [1, 2],
    [3, 4],
    [5, 6],
  ]);
  expect(pcaOrthogonalMatrix(input).to2DArray()).toEqual(
    new QrDecomposition(input).orthogonalMatrix.to2DArray(),
  );
});
