import { expect, test } from "bun:test";
import { Matrix } from "ml-matrix";
import { pcaSingularValueDecomposition } from "../src/lib/correctors/pldcorrector/pld-pca-svd";
import { pcaGeneralSingularValueDecomposition } from "../src/lib/correctors/pldcorrector/pld-pca-general-svd";
import reference from "./fixtures/pca-general-svd-reference.json";

for (const fixture of reference.cases)
  test(`economic PCA SVD exactly matches native U/S/V: ${fixture.id}`, () => {
    if (!fixture.expectedPortable) {
      expect(pcaGeneralSingularValueDecomposition(new Matrix(fixture.input))).toBeNull();
      return;
    }
    const result = pcaSingularValueDecomposition(new Matrix(fixture.input));
    const actual = [
      result.leftSingularVectors.to2DArray().flat(),
      result.diagonal,
      result.rightSingularVectors.transpose().to2DArray().flat(),
    ];
    const expected = [fixture.expectedU.flat(), fixture.expectedS, fixture.expectedVt.flat()];
    for (let field = 0; field < expected.length; field++) {
      expect(actual[field].length).toBe(expected[field].length);
      for (let i = 0; i < expected[field].length; i++)
        expect(Object.is(actual[field][i], expected[field][i])).toBe(true);
    }
  });

test("general SVD marks unsupported dimensions and exponent ranges for fallback", () => {
  expect(pcaGeneralSingularValueDecomposition(Matrix.eye(2))).toBeNull();
  expect(pcaGeneralSingularValueDecomposition(Matrix.eye(26))).toBeNull();
  expect(pcaGeneralSingularValueDecomposition(Matrix.ones(3, 513))).toBeNull();
  const extreme = Matrix.eye(3);
  extreme.set(0, 0, 2 ** 401);
  expect(pcaGeneralSingularValueDecomposition(extreme)).toBeNull();
  const nonfinite = Matrix.eye(3);
  nonfinite.set(0, 0, Number.NaN);
  expect(pcaGeneralSingularValueDecomposition(nonfinite)).toBeNull();
});
