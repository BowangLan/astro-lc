import { expect, test } from "bun:test";
import { Matrix } from "ml-matrix";
import { pcaSingularValueDecomposition } from "../src/lib/correctors/pldcorrector/pld-pca-svd";
import reference from "./fixtures/pca-two-column-svd-reference.json";

for (const fixture of reference.cases) {
  test(`two-column PCA SVD exactly matches native U/S/V: ${fixture.id}`, () => {
    const factor = pcaSingularValueDecomposition(new Matrix(fixture.a));
    const actual = [
      factor.leftSingularVectors.to2DArray().flat(),
      factor.diagonal,
      factor.rightSingularVectors.transpose().to2DArray().flat(),
    ];
    const expected = [fixture.u.flat(), fixture.s, fixture.vt.flat()];
    for (let array = 0; array < expected.length; array++) {
      expect(actual[array].length).toBe(expected[array].length);
      for (let value = 0; value < expected[array].length; value++)
        expect(Object.is(actual[array][value], expected[array][value])).toBe(true);
    }
  });
}

test("two-column PCA SVD retains the established fallback for short inputs", () => {
  const factor = pcaSingularValueDecomposition(
    new Matrix([
      [1, 0],
      [0, 1],
      [0, 0],
    ]),
  );
  expect(factor.diagonal).toEqual([1, 1]);
  expect(
    factor.leftSingularVectors.transpose().mmul(factor.leftSingularVectors).to2DArray(),
  ).toEqual([
    [1, 0],
    [0, 1],
  ]);
});
