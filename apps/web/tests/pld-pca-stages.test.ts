import { expect, test } from "bun:test";
import reference from "./fixtures/pld-pca-stage-reference.json";
import { numpyUniformRandom, randomizedPca } from "../src/lib/correctors/pldcorrector/pld-pca";
import {
  fitCoefficients,
  modelUncertainty,
  populationStd,
} from "../src/lib/correctors/pldcorrector/pld-numerics";
import { Matrix } from "ml-matrix";

test("PCA uses NumPy's exact seeded double stream and advances it across randomized calls", () => {
  const random = numpyUniformRandom(42);
  expect(Array.from({ length: 5 }, random)).toEqual([
    0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366,
    0.15601864044243652,
  ]);
  const matrix = new Matrix(reference.cases[0].input);
  const shared = numpyUniformRandom(42);
  randomizedPca(matrix, reference.cases[0].center, 3, shared);
  // A 40×28, k=3 tall PCA consumes exactly 28*(3+2) uniform doubles.
  expect(shared()).toBe(0.9624472949421112);
  const twice = numpyUniformRandom(42);
  randomizedPca(matrix, reference.cases[0].center, 3, twice);
  randomizedPca(matrix, reference.cases[0].center, 3, twice);
  expect(twice()).toBe(0.8900053418175663);
  const longStream = numpyUniformRandom(42);
  let distant = 0;
  for (let i = 0; i <= 10_000; i++) distant = longStream();
  expect(distant).toBe(0.3736408184666985);
});

test("full-rank source branch does not consume randomized projection samples", () => {
  const matrix = new Matrix(reference.cases[0].input.map((row) => row.slice(0, 3)));
  let draws = 0;
  const center = reference.cases[0].center.slice(0, 3);
  const result = randomizedPca(matrix, center, 2, () => {
    draws++;
    return 0.5;
  });
  expect(draws).toBe(0);
  expect(result.vectors.rows).toBe(40);
  expect(result.vectors.columns).toBe(3);
});

for (const fixture of reference.cases) {
  test(`randomized PCA matches the upstream component subspace: ${fixture.name}`, () => {
    const result = randomizedPca(
      new Matrix(fixture.input),
      fixture.center,
      3,
      numpyUniformRandom(42),
    );
    for (let column = 0; column < 3; column++) {
      let dot = 0;
      for (let row = 0; row < fixture.input.length; row++) {
        dot += fixture.vectors[row][column] * result.vectors.get(row, column);
      }
      const sign = Math.sign(dot);
      let max = 0;
      for (let row = 0; row < fixture.input.length; row++) {
        max = Math.max(
          max,
          Math.abs(fixture.vectors[row][column] - sign * result.vectors.get(row, column)),
        );
      }
      // This unit test validates the PCA algorithm up to SVD sign choice.
      // End-to-end flux parity continues to require exact equality.
      expect(max).toBeLessThan(1e-10);
    }
  });
}

test("PLD regression preserves float32 variance and weighted-flux intermediates", () => {
  const data = reference.regression;
  const calculate = (single: boolean) =>
    fitCoefficients(
      data.columns.map((col) => Float64Array.from(col)),
      Float64Array.from(data.flux),
      Float64Array.from(data.errors),
      data.flux.map(() => true),
      data.priors,
      single,
      single,
    ).coefficients;
  const native = calculate(true);
  const widened = calculate(false);
  expect(
    Math.max(...native.map((value, i) => Math.abs(value - data.coefficients[i]))),
  ).toBeLessThan(1e-10);
  expect(
    Math.max(...widened.map((value, i) => Math.abs(value - data.coefficients[i]))),
  ).toBeGreaterThan(1e-5);
});

test("PLD retains native normal-matrix asymmetry instead of mirroring a triangle", () => {
  const data = reference.regression;
  const fit = fitCoefficients(
    data.columns.map((col) => Float64Array.from(col)),
    Float64Array.from(data.flux),
    Float64Array.from(data.errors),
    data.flux.map(() => true),
    data.priors,
    true,
    true,
  );
  // X.T @ (X / variance) has two independently rounded off-diagonal sums.
  expect(fit.precision.get(0, 1)).toBe(data.precision[0][1]);
  expect(fit.precision.get(1, 0)).toBe(data.precision[1][0]);
  expect(fit.precision.get(0, 1)).not.toBe(fit.precision.get(1, 0));
});

test("a nonsingular LU regression is accepted when rounded precision is not positive definite", () => {
  const columns = [
    Float64Array.from([115703.63608188927, 148659.3776382506, 137582.04211480916]),
    Float64Array.from([115703.63639251149, 148659.3772519571, 137582.04236185213]),
  ];
  const fit = fitCoefficients(
    columns,
    Float64Array.from([1, 2, 3]),
    new Float64Array(3).fill(1),
    [true, true, true],
    [1e20, 1e20],
  );
  expect(fit.cholesky).toBeNull();
  expect(fit.coefficients.every(Number.isFinite)).toBe(true);
  const modelError = modelUncertainty(
    columns,
    fit.coefficients,
    fit.cholesky,
    3,
    42,
    fit.precision,
  );
  expect(modelError.every((value) => Number.isFinite(value) && value >= 0)).toBe(true);
});

test("float64 prior scale uses NumPy's two-pass variance at a large baseline", () => {
  expect(
    populationStd([
      1e12 + 0.1,
      1e12 + 0.2,
      1e12 + 0.3,
      1e12 + 0.5,
      1e12 + 0.9,
      1e12 + 0.04,
      1e12 + 1.3,
      1e12 + 0.01,
      1e12 + 0.09,
    ]),
  ).toBe(0.4196665339922929);
});
