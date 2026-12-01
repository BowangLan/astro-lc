import { expect, test } from "bun:test";
import reference from "./fixtures/sff-numerical-reference.json";
import { correctSffLightCurve } from "../src/lib/correctors/sffcorrector/sffcorrector";
import {
  createSplineColumns,
  createSparseSplineColumns,
  estimateArclength,
  mean,
  median,
  populationStd,
} from "../src/lib/correctors/sffcorrector/sff-numerics";

test("SFF reductions preserve exact NumPy source-dtype rounding and pairwise accumulation", () => {
  for (const fixture of reference.statistics) {
    const sample =
      fixture.storage === "float32"
        ? Float32Array.from(fixture.values)
        : Float64Array.from(fixture.values);
    expect(mean(sample)).toBe(fixture.mean);
    expect(median(sample)).toBe(fixture.median);
    expect(populationStd(sample)).toBe(fixture.std);
  }
});

test("SFF dense and sparse splines exactly match upstream basis entries", () => {
  for (const fixture of reference.splines) {
    const calculate = fixture.sparse ? createSparseSplineColumns : createSplineColumns;
    const columns = calculate(Float64Array.from(fixture.x), {
      degree: fixture.degree,
      nKnots: fixture.nKnots,
    });
    // The suite's numerical-array rule treats the two signed zeros as equal.
    expect(columns.map((column) => [...column].map((v) => (v === 0 ? 0 : v)))).toEqual(
      fixture.columns.map((column) => column.map((v) => (v === 0 ? 0 : v))),
    );
  }
});

test("SFF arclength uses upstream square/add/sqrt rounding", () => {
  const fixture = reference.arclength;
  expect([...estimateArclength(fixture.col, fixture.row)]).toEqual(fixture.value);
});

test("SFF uncertainties preserve upstream normalization and variance dtypes", () => {
  // Lightkurve 2.6.0 / NumPy 2.5.5 / Astropy 8.0.3 SFFCorrector outputs for
  // this synthetic input, with default propagate_errors=False. Float32 errors
  // are squared in float32 before adding the float64 (zero) model variance.
  const cases = [
    {
      Flux: Float32Array,
      Error: Float32Array,
      expected: [0.10000000353902572, 0.20000000707805143, 0.30000000596046444, 1.1000000173395328],
    },
    { Flux: Float32Array, Error: Float64Array, expected: [0.1, 0.2, 0.3, 1.1] },
    {
      Flux: Float64Array,
      Error: Float32Array,
      expected: [0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 1.100000023841858],
    },
    { Flux: Float64Array, Error: Float64Array, expected: [0.1, 0.2, 0.3, 1.1] },
  ];
  const count = 128;
  for (const { Flux, Error: ErrorStorage, expected } of cases) {
    const input = {
      time: Float64Array.from({ length: count }, (_, i) => i * 0.1),
      flux: new Flux(count).fill(2),
      fluxError: ErrorStorage.from({ length: count }, (_, i) => [0.1, 0.2, 0.3, 1.1][i % 4]),
      centroidCol: Float64Array.from({ length: count }, (_, i) => i * 0.01),
      centroidRow: Float64Array.from({ length: count }, (_, i) => i * 0.02),
      unit: "e-/s",
    };
    const originalError = input.fluxError.slice();
    const result = correctSffLightCurve(input, { windows: 1 });
    expect([...result.fluxError]).toEqual(Array.from({ length: count }, (_, i) => expected[i % 4]));
    expect(input.fluxError).toEqual(originalError);
  }
});

test("SFF validates nonpositive uncertainties before removing missing centroids", () => {
  const count = 128;
  const input = {
    time: Float64Array.from({ length: count }, (_, i) => i * 0.1),
    flux: new Float32Array(count).fill(2),
    fluxError: new Float32Array(count).fill(0.1),
    centroidCol: Float64Array.from({ length: count }, (_, i) => i * 0.01),
    centroidRow: Float64Array.from({ length: count }, (_, i) => i * 0.02),
    unit: "e-/s",
  };
  input.fluxError[10] = 0;
  input.centroidCol[10] = NaN;
  expect(() => correctSffLightCurve(input, { windows: 1 })).toThrow(
    "smaller than or equal to zero",
  );
});

test("SFF restores the raw mean even for a dimensionless input", () => {
  const count = 128;
  const input = {
    time: Float64Array.from({ length: count }, (_, i) => i * 0.1),
    flux: new Float64Array(count).fill(2),
    fluxError: new Float64Array(count).fill(0.1),
    centroidCol: Float64Array.from({ length: count }, (_, i) => i * 0.01),
    centroidRow: Float64Array.from({ length: count }, (_, i) => i * 0.02),
    unit: "",
  };
  const result = correctSffLightCurve(input, { windows: 1 });
  expect(result.flux[0]).toBeGreaterThan(3.99);
  for (let i = 0; i < count; i++) {
    expect(result.flux[i]).toBe(input.flux[i] * 2 - result.diagnostics.model[i]);
  }
});

test("SFF rejects normalized negative uncertainties from a negative background median", () => {
  const count = 128;
  const input = {
    time: Float64Array.from({ length: count }, (_, i) => i * 0.1),
    flux: new Float32Array(count).fill(-2645),
    fluxError: new Float32Array(count).fill(5.6),
    centroidCol: Float64Array.from({ length: count }, (_, i) => i * 0.01),
    centroidRow: Float64Array.from({ length: count }, (_, i) => i * 0.02),
    unit: "e-/s",
  };
  expect(() => correctSffLightCurve(input, { windows: 1 })).toThrow(
    "smaller than or equal to zero",
  );
});

test("SFF normalizes and restores the mean before removing missing centroid rows", () => {
  const count = 128;
  const input = {
    time: Float64Array.from({ length: count }, (_, i) => i * 0.1),
    flux: Float64Array.from({ length: count }, (_, i) => (i < 64 ? 2 : 4)),
    fluxError: new Float64Array(count).fill(0.1),
    centroidCol: Float64Array.from({ length: count }, (_, i) => i * 0.01),
    centroidRow: Float64Array.from({ length: count }, (_, i) => i * 0.02),
    unit: "e-/s",
  };
  input.centroidCol[0] = NaN;
  const actual = correctSffLightCurve(input, { windows: 1 });
  const normalized = correctSffLightCurve(
    {
      ...input,
      flux: Float64Array.from(input.flux, (v) => v / 3),
      fluxError: Float64Array.from(input.fluxError, (v) => v / 3),
      unit: "",
    },
    { windows: 1 },
  );
  expect(Number.isNaN(actual.flux[0])).toBe(true);
  for (let i = 1; i < count; i++) expect(actual.flux[i]).toBe(normalized.flux[i] * 3);
});

test("SFF clipping statistics include fit-excluded cadences in the pinned Astropy runtime", () => {
  const count = 128;
  const input = {
    time: Float64Array.from({ length: count }, (_, i) => i * 0.1),
    flux: Float32Array.from(
      { length: count },
      (_, i) => 100 + 0.05 * Math.sin(i * 0.3) + (i < 40 ? (i % 2 ? 20 : -20) : 0),
    ),
    fluxError: new Float32Array(count).fill(0.1),
    centroidCol: Float64Array.from({ length: count }, (_, i) => i * 0.01),
    centroidRow: Float64Array.from({ length: count }, (_, i) => i * 0.02),
    unit: "e-/s",
  };
  input.flux[70] = 103;
  const cadenceMask = Array.from({ length: count }, (_, i) => i >= 40);
  const result = correctSffLightCurve(input, {
    windows: 1,
    bins: 3,
    degree: 1,
    cadence_mask: cadenceMask,
    sigma: 3,
    niters: 3,
  });
  // Native sigma_clip sees the excluded ±20 residual population too, so the
  // included +3 cadence does not become an outlier. The fit mask still excludes
  // the requested first 40 cadences.
  expect(result.diagnostics.fitMask).toEqual(cadenceMask);
});
