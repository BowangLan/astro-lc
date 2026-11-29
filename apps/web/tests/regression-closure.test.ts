import { expect, test } from "bun:test";
import {
  fitRegressionCoefficients,
  multiplyColumns,
} from "../src/lib/correctors/sffcorrector/sff-numerics";

test("sparse regression preserves SciPy's float32 reciprocal-before-multiply weights", () => {
  // Independently evaluated with SciPy 1.18.1 csr_matrix:
  // X.T.dot(X.multiply(csr_matrix(1 / errors[:, None] ** 2))).toarray()
  // Dense X / variance is a different operation for float32 uncertainties.
  const rows = [
    [1, 0.25],
    [0.5, 2],
    [1.5, -0.75],
    [0.125, 1],
  ];
  const columns = [0, 1].map((j) => Float64Array.from(rows, (row) => row[j]));
  const fit = fitRegressionCoefficients(
    columns,
    Float32Array.from([1.2, 0.9, 1.4, 1.1]),
    Float32Array.from([0.17, 0.39, 0.81, 0.27]),
    [true, true, true, true],
    [0, 0],
    [Infinity, Infinity],
    true,
  );
  expect(fit.precision.to2DArray()).toEqual([
    [39.88941952586174, 15.225140869617462],
    [15.225140869617462, 43.03587958216667],
  ]);
  expect(fit.target.to1DArray()).toEqual([49.56794857978821, 35.70374095439911]);
});

test("regression normal matrices retain native fused product residuals", () => {
  // Native dense X.T.dot(X) and CSR X.T.dot(X) both yield -2**-54 here.
  // Rounding the second product separately destroys that off-diagonal entry.
  for (const sparse of [false, true]) {
    const fit = fitRegressionCoefficients(
      [Float64Array.from([1, 1 + 2 ** -27]), Float64Array.from([-1, 1 - 2 ** -27])],
      Float64Array.from([0, 1]),
      Float64Array.from([1, 1]),
      [true, true],
      [0, 0],
      [Infinity, Infinity],
      sparse,
    );
    expect(fit.precision.get(0, 1)).toBe(-(2 ** -54));
    expect(fit.precision.get(1, 0)).toBe(-(2 ** -54));
  }
});

test("sparse model multiplication follows the native sorted CSR FMA order", () => {
  const columns = [Float64Array.from([-1]), Float64Array.from([1 + 2 ** -27])];
  const coefficients = [1, 1 - 2 ** -27];
  expect(multiplyColumns(columns, coefficients, 1, true)[0]).toBe(-(2 ** -54));
  expect(multiplyColumns(columns, coefficients, 1, false)[0]).toBe(0);
});
