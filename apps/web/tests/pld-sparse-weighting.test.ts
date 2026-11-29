import { expect, test } from "bun:test";
import { fitCoefficients, multiplyColumns } from "../src/lib/correctors/pldcorrector/pld-numerics";
import sparseProduct from "./fixtures/pld-sparse-product-reference.json";

// Independent native SciPy sparse/NumPy 2.5.5 fixture: X.T @
// X.multiply(csr_matrix(1 / errors[:, None] ** 2)) + diag(1 / priors**2).
// All products/sums in this integer X fixture are exactly representable, so it
// isolates reciprocal dtype/order from vendor BLAS accumulation differences.
test("PLD sparse weighting rounds the float32 reciprocal before multiplying X", () => {
  const columns = [Float64Array.of(1, 2, 3, 4, 5), Float64Array.of(-2, 1, 2, -1, 3)];
  const flux = Float64Array.of(12, 14, 9, 18, 25);
  const errors = Float64Array.from(Float32Array.of(0.3, 0.7, 1.1, 0.4, 0.9));
  const calculate = (sparse: boolean) =>
    fitCoefficients(
      columns,
      flux,
      errors,
      Array(5).fill(true),
      [10, 20],
      true,
      true,
      sparse,
    ).precision.to2DArray();
  expect(calculate(true)).toEqual([
    [157.58658439874648, -19.663389444351196],
    [-19.663389444351196, 67.1546555185318],
  ]);
  expect(calculate(false)).not.toEqual(calculate(true));
});

test("PLD sparse model multiplication preserves native CSR fused accumulation", () => {
  const columns = sparseProduct.columns.map((column) => Float64Array.from(column));
  const coefficients = Float64Array.from(sparseProduct.coefficients);
  const actual = multiplyColumns(columns, coefficients, sparseProduct.expected.length, true);
  expect([...actual]).toEqual(sparseProduct.expected);
  const former = sparseProduct.expected.map((_, row) =>
    columns.reduce((sum, column, index) => sum + column[row] * coefficients[index], 0),
  );
  expect(former).not.toEqual(sparseProduct.expected);
});
