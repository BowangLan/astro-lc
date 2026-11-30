import { expect, test } from "bun:test";
import { flattenLightCurve } from "../src/lib/lightcurve/flatten/flatten-lightcurve";
import type { FluxInput } from "../src/lib/periodogram/period-search/period-search-types";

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
