import { expect, test } from "bun:test";
import { searchBls } from "../src/lib/periodogram/period-search/bls-search";
import { median } from "../src/lib/periodogram/period-search/period-search-numerics";
import { searchPeriods } from "../src/lib/periodogram/period-search/period-search";

// Synthetic reference from Astropy 8.0.3 BoxLeastSquares.power(method="fast",
// objective="likelihood", oversample=10). Binary input values make accumulation
// exact with or without native fused multiply-add; no cached scientific inputs.
const time = Float64Array.from([
  0, 0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.4375, 0.5, 0.5625, 0.6875, 0.8125, 0.9375, 1, 1.125,
  1.25, 1.4375, 1.5625, 1.8125, 2.0625, 2.3125,
]);
const flux = Float64Array.from([
  10, 8, 8, 10, 11, 10, 10, 10, 8, 10, 11, 10, 10, 8, 11, 10, 8, 11, 8, 11,
]);
const errors = Float64Array.from(time, (_, i) => [0.5, 1, 2][i % 3]);
const periods = Float64Array.from([0.5, 0.6875, 0.8125, 1.125]);
const durations = [0.125, 0.2];
const centered = Float64Array.from(flux, (value) => value - median(flux));

test("fast BLS matches Astropy weighted likelihood, duration grid, and padded phase windows", () => {
  const result = searchBls(
    time,
    centered,
    Float64Array.from(errors, (e) => 1 / (e * e)),
    periods,
    durations,
  );
  expect([...result.power]).toEqual([
    16.86496730083234, 2.8440860215053765, 4.3912995902822916, 6.686223254400011,
  ]);
  expect([...result.duration]).toEqual([0.125, 0.2, 0.2, 0.125]);
  expect([...result.transitTime]).toEqual([0.075, 0.1, 0.36250000000000004, 0.8875000000000001]);
});

test("fast BLS preserves native contracted weighted sums for nonbinary uncertainties", () => {
  // Astropy 8.0.3 arm64 fast BLS reference, using the synthetic sequence above.
  // Separate multiply/add loses last bits in both global and phase-bin sums.
  const uncertainties = Float64Array.from(time, (_, i) => [0.3, 0.7, 1.1][i % 3]);
  const nonbinaryFlux = Float64Array.from(flux, (value, i) => value + [0.03, 0.07, 0.11][i % 3]);
  const result = searchBls(
    time,
    Float64Array.from(nonbinaryFlux, (value) => value - median(nonbinaryFlux)),
    Float64Array.from(uncertainties, (e) => 1 / (e * e)),
    periods,
    durations,
  );
  expect([...result.power]).toEqual([
    41.134808024791255, 7.626292711128832, 11.012140017644784, 18.809995602505843,
  ]);
  expect([...result.duration]).toEqual([0.125, 0.2, 0.2, 0.125]);
  expect([...result.transitTime]).toEqual([0.075, 0.1, 0.36250000000000004, 0.8875000000000001]);
});

test("fast BLS matches Astropy without uncertainties", () => {
  const result = searchBls(
    time,
    centered,
    new Float64Array(time.length).fill(1),
    periods,
    durations,
  );
  expect([...result.power]).toEqual([
    16.668367346938776, 2.7222222222222223, 2.007497116493656, 1.5083102493074794,
  ]);
  expect([...result.duration]).toEqual([0.125, 0.2, 0.125, 0.125]);
  expect([...result.transitTime]).toEqual([0.075, 0.1, 0.075, 0.5750000000000001]);
});

test("requested durations are rounded onto the fixed shortest-duration phase grid", () => {
  const result = searchBls(
    time,
    centered,
    Float64Array.from(errors, (e) => 1 / (e * e)),
    periods,
    [0.125, 0.19],
  );
  expect([...result.duration]).toEqual([0.125, 0.1875, 0.1875, 0.125]);
});

test("ties retain the first duration and first phase in Astropy search order", () => {
  const t = Float64Array.from([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]);
  const y = Float64Array.from([0, -2, 0, 0, 0, -2, 0, 0, 0]);
  const w = new Float64Array(t.length).fill(1);
  const shortFirst = searchBls(t, y, w, Float64Array.of(1), [0.125, 0.1875]);
  const longFirst = searchBls(t, y, w, Float64Array.of(1), [0.1875, 0.125]);
  expect([...shortFirst.power]).toEqual([4]);
  expect([...longFirst.power]).toEqual([4]);
  expect([...shortFirst.duration]).toEqual([0.125]);
  expect([...longFirst.duration]).toEqual([0.1875]);
  expect([...shortFirst.transitTime]).toEqual([0.2]);
  expect([...longFirst.transitTime]).toEqual([0.16875]);
});

test("search integration uses relative days, restores epochs, and preserves input arrays", () => {
  const input = {
    time,
    flux,
    fluxError: errors,
    sourceIndices: Uint32Array.from(time, (_, i) => i),
  };
  const before = { time: time.slice(), flux: flux.slice(), errors: errors.slice() };
  const settings = {
    method: "bls" as const,
    flatten: false,
    windowLength: 101,
    minimumPeriod: 0.5,
    maximumPeriod: 1.125,
    frequencyFactor: 1,
    durations,
  };
  const result = searchPeriods(input, settings);
  const offset = -128;
  const shifted = searchPeriods(
    { ...input, time: Float64Array.from(time, (t) => t + offset) },
    settings,
  );
  expect(shifted.period).toEqual(result.period);
  expect(shifted.power).toEqual(result.power);
  expect(shifted.duration).toEqual(result.duration);
  expect(shifted.transitTime).toEqual(Float64Array.from(result.transitTime, (t) => t + offset));
  expect(input.time).toEqual(before.time);
  expect(input.flux).toEqual(before.flux);
  expect(input.fluxError).toEqual(before.errors);
  const unweighted = searchPeriods({ ...input, fluxError: undefined }, settings);
  const invalidErrors = searchPeriods({ ...input, fluxError: errors.map(() => NaN) }, settings);
  expect(invalidErrors.weighting).toBe("unweighted");
  expect(invalidErrors.power).toEqual(unweighted.power);
});

test("BLS rejects invalid durations and excessive phase-grid allocation explicitly", () => {
  const w = new Float64Array(time.length).fill(1);
  expect(() => searchBls(time, centered, w, periods, [0.125, 0.6])).toThrow("not exceed");
  expect(() => searchBls(time, centered, w, periods, [1e-20])).toThrow("epsilon");
  expect(() => searchBls(time, centered, w, periods, [0.00001])).toThrow("100,000 bins");
});
