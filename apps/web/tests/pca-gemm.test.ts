import { expect, test } from "bun:test";
import { multiplyDenseMatrices } from "../src/lib/numerics/blas/blas-dense-matrix-product";

test("dense PCA matrix multiplication preserves native fused residuals", () => {
  const delta = 2 ** -27;
  const actual = multiplyDenseMatrices(
    [
      [-1, 1 + delta],
      [-1, 1 - delta],
    ],
    [
      [1, 1],
      [1 - delta, 1 + delta],
    ],
  );
  expect(actual.map((row) => Array.from(row))).toEqual([
    [-(2 ** -54), 2 * delta + delta * delta],
    [-2 * delta + delta * delta, -(2 ** -54)],
  ]);
});

test("dense matrix products preserve rectangular dimensions and reject invalid shapes", () => {
  expect(
    multiplyDenseMatrices(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      [
        [1, 2],
        [3, 4],
        [5, 6],
      ],
    ).map((row) => Array.from(row)),
  ).toEqual([
    [22, 28],
    [49, 64],
  ]);
  expect(() => multiplyDenseMatrices([[1, 2]], [[1]])).toThrow("dimensions must agree");
});
