import { expect, test } from "bun:test";
import reference from "./fixtures/column-gemv-closure-reference.json";
import { multiplyDenseColumnMajor } from "../src/lib/numerics/blas/blas-dense-column-major";

for (const group of ["normal", "positive", "cancellation", "binary-scaled"]) {
  test(`F GEMV preserves native reduction and contraction: ${group}`, () => {
    for (const fixture of reference.cases.filter((item) => item.id.startsWith(`${group}-`))) {
      const columns = fixture.values.map((value) => {
        const column = new Float64Array(fixture.shape[0]);
        column[fixture.row] = value;
        return column;
      });
      const actual = multiplyDenseColumnMajor(
        columns,
        Float64Array.from(fixture.coefficients),
        fixture.shape[0],
      );
      expect(Object.is(actual[fixture.row], fixture.expected)).toBe(true);
    }
  });
}

test("the independent F GEMV fixtures detect the former sequential accumulation", () => {
  const differences = reference.cases.filter((fixture) => {
    let sequential = 0;
    for (let i = 0; i < fixture.values.length; i++) {
      sequential += fixture.values[i] * fixture.coefficients[i];
    }
    return !Object.is(sequential, fixture.expected);
  });
  expect(differences.length).toBeGreaterThan(100);
});
