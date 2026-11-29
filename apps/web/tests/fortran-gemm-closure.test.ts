import { expect, test } from "bun:test";
import { multiplyFortranMatrices } from "../src/lib/numerics/blas/blas-fortran-matrix-product";
import { fusedMultiplyAdd } from "../src/lib/numerics/ieee754/ieee754-arithmetic";
import reference from "./fixtures/fortran-gemm-reference.json";

const hash = (rows: readonly ArrayLike<number>[]) =>
  Bun.CryptoHasher.hash("sha256", Float64Array.from(rows.flatMap((row) => Array.from(row))), "hex");

function inputs(fixture: (typeof reference.cases)[number]) {
  let state = fixture.seed;
  const value = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const result = state / 4294967296 - 0.5;
    if (fixture.family === "positive") return Math.abs(result);
    if (fixture.family === "scaled") return result * 2 ** ((state % 49) - 24);
    return result;
  };
  const [rows, inner, width] = fixture.shape;
  const left = Array.from({ length: rows }, () => Float64Array.from({ length: inner }, value));
  const right = Array.from({ length: inner }, () => Float64Array.from({ length: width }, value));
  return { left, right };
}

for (const family of ["signed", "positive", "scaled"]) {
  test(`Fortran DGEMM matches native output bits at dispatch and tile boundaries: ${family}`, () => {
    for (const fixture of reference.cases.filter((item) => item.family === family)) {
      const { left, right } = inputs(fixture);
      expect(hash([...left, ...right])).toBe(fixture.inputSha256);
      expect(hash(multiplyFortranMatrices(left, right))).toBe(fixture.expectedSha256);
    }
  });
}

test("small paired Fortran output tiles and scalar tails preserve native fused residuals", () => {
  expect(
    multiplyFortranMatrices(reference.cancellation.left, reference.cancellation.right).map((row) =>
      Array.from(row),
    ),
  ).toEqual(reference.cancellation.expected);
  expect(reference.cancellation.expected[0][0]).toBe(0);
  expect(reference.cancellation.expected[4][0]).toBe(-(2 ** -54));
});

test("native Fortran fixtures reject a blanket sequential FMA matrix product", () => {
  let differences = 0;
  for (const fixture of reference.cases) {
    const { left, right } = inputs(fixture);
    const sequential = left.map((row) =>
      Float64Array.from({ length: fixture.shape[2] }, (_, column) => {
        let sum = 0;
        for (let k = 0; k < row.length; k++) sum = fusedMultiplyAdd(row[k], right[k][column], sum);
        return sum;
      }),
    );
    if (hash(sequential) !== fixture.expectedSha256) differences++;
  }
  expect(differences).toBeGreaterThan(20);
});

test("Fortran matrix multiplication rejects incompatible dimensions", () => {
  expect(() => multiplyFortranMatrices([[1, 2]], [[1]])).toThrow("dimensions must agree");
});
