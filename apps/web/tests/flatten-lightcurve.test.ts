import { expect, test } from "bun:test";
import { flattenLightCurve } from "../src/lib/lightcurve/flatten/flatten-lightcurve";
import type { FluxInput } from "../src/lib/lightcurve/light-curve-data";

function curve(flux: number[]): FluxInput {
  return {
    time: Float64Array.from(flux, (_, i) => i * 0.02),
    flux: Float64Array.from(flux),
    fluxError: Float64Array.from(flux, () => 0.02),
    sourceIndices: Uint32Array.from(flux, (_, i) => i + 10),
  };
}

test("flatten agrees with reference trends for flares, transits, gaps, and final-iteration clipping", async () => {
  const fixture = await Bun.file(
    new URL("./fixtures/flatten-reference.json", import.meta.url),
  ).json();
  for (const entry of fixture.cases) {
    const input: FluxInput = {
      time: Float64Array.from(entry.time),
      flux: Float64Array.from(entry.flux),
      fluxError: Float64Array.from(entry.fluxError),
      sourceIndices: Uint32Array.from(entry.time, (_, i) => i * 2),
    };
    const before = input.flux.slice();
    const { curve: flat, trend } = flattenLightCurve(input, {
      windowLength: entry.options.window_length,
      polyorder: entry.options.polyorder,
      iterations: entry.options.niters,
    });
    expect(flat.time).toBe(input.time);
    expect(flat.sourceIndices).toBe(input.sourceIndices);
    expect(input.flux).toEqual(before);
    expect(flat.flux.length).toBe(input.flux.length);
    for (let i = 0; i < trend.length; i++) {
      expect(Math.abs(trend[i] - entry.trend[i]), `${entry.name} trend[${i}]`).toBeLessThan(1e-8);
      expect(Math.abs(flat.flux[i] - entry.flat[i]), `${entry.name} flux[${i}]`).toBeLessThan(
        1e-10,
      );
      expect(Math.abs(flat.fluxError![i] - entry.flatError[i])).toBeLessThan(1e-12);
    }
  }
});

test("flatten preserves constant and short curves and missing flux row identities", () => {
  const input = curve([4, 4, NaN, 4, 4]);
  const { curve: flat, trend } = flattenLightCurve(input);
  expect([...trend]).toEqual([4, 4, 4, 4, 4]);
  expect([...flat.flux]).toEqual([1, 1, NaN, 1, 1]);
  expect(flat.sourceIndices).toBe(input.sourceIndices);
  expect([...flat.fluxError!]).toEqual([0.005, 0.005, 0.005, 0.005, 0.005]);
  expect(flattenLightCurve(curve([2])).curve.flux[0]).toBe(1);
  expect(flattenLightCurve(curve([])).trend.length).toBe(0);
});

test("flatten scales uncertainties by the signed trend, as Lightkurve does", () => {
  // Lightkurve 2.6.0: flux_err / trend_signal, also for negative flux baselines.
  const input = curve([-4, -4, -4, -4, -4]);
  const { curve: flat, trend } = flattenLightCurve(input);
  expect([...trend]).toEqual([-4, -4, -4, -4, -4]);
  expect([...flat.flux]).toEqual([1, 1, 1, 1, 1]);
  expect([...flat.fluxError!]).toEqual([-0.005, -0.005, -0.005, -0.005, -0.005]);
  expect([...input.fluxError!]).toEqual([0.02, 0.02, 0.02, 0.02, 0.02]);
});

test("flatten matches SciPy extrapolation of clipped rows between short segments", () => {
  const input = curve([90, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24, -90]);
  input.time = Float64Array.from(input.time, (_, i) => i * 0.13 + (i >= 6 ? 2.7 : 0));
  const { curve: flat, trend } = flattenLightCurve(input, { sigma: 2 });
  // Generated independently with installed Lightkurve 2.6.0 / SciPy 1.18.1:
  // LightCurve(time=input.time, flux=input.flux, flux_err=[.02]*12)
  //   .flatten(window_length=101, sigma=2, return_trend=True)
  // The excursions at either end are clipped. Each short segment is fit by
  // its median, isolating interpolation from polynomial-solver roundoff.
  expect([...trend]).toEqual([12, 12, 12, 12, 12, 12, 22, 22, 22, 22, 22, 21.999999999999996]);
  expect(flat.flux[0]).toBe(7.5);
  expect(flat.flux[11]).toBe(-4.090909090909092);
  expect(flat.sourceIndices).toBe(input.sourceIndices);
});

test("flatten rejects unusable contracts and invalid scientific settings", () => {
  const input = curve([1, 2, 3, 4, 5]);
  expect(() => flattenLightCurve(input, { iterations: 0 })).toThrow("iterations");
  expect(() => flattenLightCurve(input, { sigma: 0 })).toThrow("sigma");
  expect(() => flattenLightCurve(input, { breakTolerance: -1 })).toThrow("gap tolerance");
  expect(() => flattenLightCurve(input, { windowLength: 4 })).toThrow("odd integer");
  expect(() => flattenLightCurve({ ...input, fluxError: new Float64Array(1) })).toThrow(
    "matching lengths",
  );
  expect(() => flattenLightCurve({ ...input, time: Float64Array.from([0, 2, 1, 3, 4]) })).toThrow(
    "sorted",
  );
  expect(() => flattenLightCurve(curve([NaN, NaN]))).toThrow("No finite samples");
  expect(() => flattenLightCurve(curve([0, 0]))).toThrow("zero or non-finite trend");
});
