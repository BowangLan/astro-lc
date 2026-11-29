import { expect, test } from "bun:test";
import reference from "./fixtures/dense-gemv-closure-reference.json";
import { multiplyDenseRowMajor } from "../src/lib/numerics/blas/blas-dense-row-major";

for (const group of ["normal", "positive", "cancellation", "binary-scaled"]) {
  test(`C GEMV preserves native reduction and contraction: ${group}`, () => {
    for (const fixture of reference.cases.filter((item) => item.id.startsWith(`${group}-`))) {
      const columns = fixture.values.map((value) => {
        const column = new Float64Array(fixture.shape[0]);
        column[fixture.row] = value;
        return column;
      });
      const actual = multiplyDenseRowMajor(
        columns,
        Float64Array.from(fixture.coefficients),
        fixture.shape[0],
      );
      expect(Object.is(actual[fixture.row], fixture.expected)).toBe(true);
    }
  });
}

test("the independent C GEMV fixtures detect the former sequential accumulation", () => {
  const differences = reference.cases.filter((fixture) => {
    let sequential = 0;
    for (let i = 0; i < fixture.values.length; i++) {
      sequential += fixture.values[i] * fixture.coefficients[i];
    }
    return !Object.is(sequential, fixture.expected);
  });
  expect(differences.length).toBeGreaterThan(100);
});
