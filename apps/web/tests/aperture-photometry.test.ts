import { expect, test } from "bun:test";
import { selectBrightPixels } from "../src/features/studio/aperture-photometry";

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
