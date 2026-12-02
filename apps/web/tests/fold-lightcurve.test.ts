import { expect, test } from "bun:test";
import { foldLightCurve } from "../src/lib/lightcurve/fold/fold-lightcurve";
import {
  elapsedFoldSeconds,
  foldSecondsToDays,
  splitFoldDays,
} from "../src/lib/lightcurve/fold/fold-time-arithmetic";
import type { FluxInput } from "../src/lib/lightcurve/light-curve-data";

function curve(time: number[]): FluxInput {
  return {
    time: Float64Array.from(time),
    flux: Float64Array.from(time, (_, i) => 100 + i),
    fluxError: Float64Array.from(time, (_, i) => (i + 1) / 100),
    sourceIndices: Uint32Array.from(time, (_, i) => 50 + i),
  };
}

// Synthetic vectors evaluated with installed Lightkurve 2.6.0 / Astropy 8.0.3:
// lc = LightCurve(time=Time(times, format=fmt, scale="tdb"), flux=np.arange(len(times)))
// lc["source_index"] = np.arange(len(times))
// result = lc.fold(period=period, epoch_time=epoch)
// Expected values are result.time.jd and result["source_index"], without rounding.
// No real scientific inputs or generated benchmark reports are required by these tests.
test("fold follows seconds-based arithmetic on decimal days, including negative elapsed time", () => {
  const input = curve([0.1, 0.2, 0.3, 0.4, 1.23456789012345, -0.7, 8.9, -10.9]);
  const before = structuredClone(input);
  const result = foldLightCurve(input, 3.25, 0.17);
  expect([...result.time]).toEqual([
    -1.32, -1.02, -0.87, -0.07, 0.03, 0.13, 0.23, 1.0645678901234499,
  ]);
  const order = [7, 6, 5, 0, 1, 2, 3, 4];
  expect([...result.sourceIndices]).toEqual(order.map((i) => input.sourceIndices[i]));
  expect([...result.originalTime]).toEqual(order.map((i) => input.time[i]));
  expect([...result.flux]).toEqual(order.map((i) => input.flux[i]));
  expect([...result.fluxError!]).toEqual(order.map((i) => input.fluxError![i]));
  expect(result.period).toBe(3.25);
  expect(result.epoch).toBe(0.17);
  expect(input).toEqual(before);
});

test("fold preserves small offsets without adding the large BTJD/BKJD reference", () => {
  const input = curve([1354.1, 1354.2, 1373.6, 1380.123456789, 1340.17, 1335.9]);
  for (const [format, referenceBjd] of [
    ["btjd", 2457000],
    ["bkjd", 2454833],
  ] as const) {
    input.timeMetadata = { unit: "d", format, scale: "tdb", referenceBjd };
    const result = foldLightCurve(input, 3, 1354.1);
    expect([...result.time]).toEqual([
      -1.5, -0.9765432109998073, -0.19999999999981674, 0, 0.10000000000013642, 1.0700000000001644,
    ]);
    expect([...result.sourceIndices]).toEqual([52, 53, 55, 50, 51, 54]);
  }
});

test("fold keeps two-part elapsed times for a distant epoch", () => {
  const input = curve([0.123456789012345, 1.125, -2.75, 1000000.125]);
  input.timeMetadata = { unit: "d", format: "jd", scale: "tdb" };
  const result = foldLightCurve(input, 7.1, 2457000.123456789);
  expect([...result.time]).toEqual([
    -2.4, -1.8984567891226876, -1.3984567892992938, 1.8265432107007062,
  ]);
  expect([...result.sourceIndices]).toEqual([50, 53, 51, 52]);
});

test("fold matches native wrap boundaries and retains input order at equal phases", () => {
  const input = curve([
    -4.5, -1.5000000000000002, -1.5, -1.4999999999999998, 1.4999999999999998, 1.5,
    1.5000000000000002, 4.5,
  ]);
  const result = foldLightCurve(input, 3, 0);
  expect([...result.time]).toEqual([
    -1.5, -1.5, -1.5, -1.5, -1.4999999999999996, -1.4999999999999996, 1.4999999999999996,
    1.4999999999999996,
  ]);
  expect([...result.sourceIndices]).toEqual([50, 52, 55, 57, 53, 56, 51, 54]);
  for (const phase of result.time) {
    expect(phase).toBeGreaterThanOrEqual(-1.5);
    expect(phase).toBeLessThan(1.5);
  }
});

test("fold defaults epoch to the first input cadence and supports absent uncertainties", () => {
  const input = curve([4, 1, 7, 2.5, 5.5]);
  delete input.fluxError;
  const result = foldLightCurve(input, 3);
  expect(result.epoch).toBe(4);
  expect([...result.time]).toEqual([-1.5, -1.5, 0, 0, 0]);
  expect([...result.sourceIndices]).toEqual([53, 54, 50, 51, 52]);
  expect(result.fluxError).toBeUndefined();
  expect(Object.is(result.time[2], 0)).toBe(true);
});

test("two-part day normalization retains midpoint carries and separate seconds products", () => {
  // Astropy day_frac uses ties-to-even for its integer part; the residual is retained.
  expect(splitFoldDays(1.5)).toEqual([2, -0.5]);
  expect(splitFoldDays(2.5)).toEqual([2, 0.5]);
  expect(splitFoldDays(0.5, Number.EPSILON / 4)).toEqual([1, -0.49999999999999994]);
  expect(splitFoldDays(-0.5, -Number.EPSILON / 4)).toEqual([-1, 0.49999999999999994]);
  expect(elapsedFoldSeconds(1.23456789012345, splitFoldDays(0.1))).toBe(98026.66570666608);
  expect(elapsedFoldSeconds(0.3, splitFoldDays(1.7))).toBe(-120960);
});

test("fold preserves compensated seconds-to-days and positive remainder bits end-to-end", () => {
  // 100.6367 and 99.6133 hit compensated division (plain wrappedSeconds / 86400 is off by 1 ULP);
  // 100.13231 hits NumPy's positive remainder (unconditional ((x % p) + p) % p drops low bits).
  const input = curve([100.125, 100.6367, 100.13231, 99.6133]);
  const result = foldLightCurve(input, 3, 100.125);
  expect([...result.time]).toEqual([
    -0.5117000000000047, 0, 0.007310000000003904, 0.5117000000000047,
  ]);
  expect([...result.sourceIndices]).toEqual([53, 50, 52, 51]);
  expect(result.time[0]).not.toBe(-44210.88000000041 / 86400);
  expect(result.time[2]).not.toBe(0.007310000000003735);
  expect(result.time[3]).not.toBe(44210.88000000041 / 86400);
});

test("seconds-to-days retains compensated division before TimeDelta's final JD addition", () => {
  // Synthetic TimeDelta(123456.789012345 * u.s).jd differs from plain seconds / 86400.
  expect(foldSecondsToDays(123456.789012345)).toBe(1.4288980209762152);
  expect(foldSecondsToDays(123456.789012345)).not.toBe(123456.789012345 / 86400);
  expect(foldSecondsToDays(-123456.789012345)).toBe(-1.4288980209762152);
  expect(foldSecondsToDays(-123456.789012345)).not.toBe(-123456.789012345 / 86400);
  expect(foldSecondsToDays(0)).toBe(0);
});

test("fold rejects invalid periods and epochs and handles empty input", () => {
  const input = curve([1, 2, 3]);
  for (const period of [0, -1, Infinity, NaN, 1e308]) {
    expect(() => foldLightCurve(input, period)).toThrow("finite positive period");
  }
  for (const epoch of [Infinity, -Infinity, NaN]) {
    expect(() => foldLightCurve(input, 3, epoch)).toThrow("finite epoch");
  }
  const empty = curve([]);
  expect(() => foldLightCurve(empty, 3)).toThrow("finite epoch");
  const foldedEmpty = foldLightCurve(empty, 3, 0);
  expect([...foldedEmpty.time]).toEqual([]);
  expect([...foldedEmpty.originalTime]).toEqual([]);
  expect([...foldedEmpty.flux]).toEqual([]);
  expect([...foldedEmpty.fluxError!]).toEqual([]);
  expect([...foldedEmpty.sourceIndices]).toEqual([]);
  expect(foldedEmpty.period).toBe(3);
  expect(foldedEmpty.epoch).toBe(0);
});

test("fold rejects nonfinite timestamps and misaligned scientific columns", () => {
  expect(() => foldLightCurve(curve([0, NaN]), 3, 0)).toThrow("times must be finite");
  const input = curve([0, 1]);
  input.flux = Float64Array.of(1);
  expect(() => foldLightCurve(input, 3, 0)).toThrow("aligned lengths");
  const missingError = curve([0, 1]);
  missingError.fluxError = Float64Array.of(0.01);
  expect(() => foldLightCurve(missingError, 3, 0)).toThrow("aligned lengths");
});

test("fold orders compensated phases before rounding their display values", () => {
  const input = curve([-0.25638267591096436, -0.2563826759109644]);
  const result = foldLightCurve(input, 2.713, 1.1);
  expect([...result.time]).toEqual([-1.3563826759109645, -1.3563826759109645]);
  expect([...result.sourceIndices]).toEqual([51, 50]);
  expect([...result.originalTime]).toEqual([-0.2563826759109644, -0.25638267591096436]);
  expect([...result.flux]).toEqual([101, 100]);
  expect([...result.fluxError!]).toEqual([0.02, 0.01]);
});
