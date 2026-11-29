import { expect, test } from "bun:test";
import { selectBrightPixels, sumApertureFlux } from "../src/features/studio/aperture-photometry";
import type { FitsPixelFrames } from "../src/features/studio/fits";

test("thresholds finite median-image values using the spatial population standard deviation", () => {
  const image = Float64Array.of(0, 0, 0, 10, NaN, Infinity);
  const result = selectBrightPixels(image, 1);
  expect(result.median).toBe(0);
  expect(result.standardDeviation).toBeCloseTo(Math.sqrt(18.75), 12);
  expect(result.cutoff).toBeCloseTo(Math.sqrt(18.75), 12);
  expect(result.indices).toEqual([3]);
  expect(selectBrightPixels(image, 10).indices).toEqual([]);
  expect(selectBrightPixels(Float64Array.of(2, 2, 2), 0).indices).toEqual([]);
  expect(selectBrightPixels(Float64Array.of(NaN), 1).indices).toEqual([]);
});

test("sums only selected finite pixels in observation time order, preserving missing cadences", () => {
  const frames: FitsPixelFrames = {
    width: 3,
    height: 1,
    unit: "e-/s",
    values: Float32Array.of(1, 2, 3, NaN, 20, 30, NaN, 200, NaN),
    cadenceRows: Uint32Array.of(2, 0, 1),
    median: Float64Array.of(1, 20, 3),
    min: 1,
    max: 200,
  };
  const flux = sumApertureFlux(frames, [0, 2, 2]);
  expect(Number.isNaN(flux[0])).toBe(true);
  expect(flux[1]).toBe(4);
  expect(flux[2]).toBe(30);
  expect(() => sumApertureFlux(frames, [3])).toThrow(RangeError);
});
