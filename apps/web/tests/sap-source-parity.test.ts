import { expect, test } from "bun:test";
import reference from "./fixtures/sap-source-reference.json";
import { extractSapLightCurve } from "../src/lib/photometry/sap/sap-photometry";
import type { SapFluxMethod, SapMask } from "../src/lib/photometry/sap/sap-types";
import { centroidQuadratic } from "../src/lib/photometry/sap/sap-centroids";

const number = (value: number | string) => (typeof value === "number" ? value : Number(value));

test("quadratic patch NaN filling retains source precision before its least-squares fit", () => {
  const image = new Float32Array(7 * 9);
  image[3 * 9 + 4] = 2340.3904;
  image[3 * 9 + 5] = 13558.954;
  const mask = Array.from({ length: image.length }, (_, pixel) => pixel === 31 || pixel === 32);
  // Native float32 np.nanmean rounds the fill value. Computing that mean in
  // float64 instead makes the Hessian spuriously singular for this aperture.
  expect(centroidQuadratic(image, 9, 7, mask).every(Number.isFinite)).toBe(true);
});

test("Lightkurve extraction rejects all-NaN quadratic apertures before fitting", () => {
  expect(() =>
    extractSapLightCurve(
      {
        time: Float64Array.of(1, 2),
        pixelFrames: {
          width: 3,
          height: 3,
          values: new Float32Array(18).fill(NaN),
          cadenceRows: Uint32Array.of(0, 1),
        },
      },
      { aperture_mask: "all", centroid_method: "quadratic" },
    ),
  ).toThrow("All-NaN slice encountered");
});

for (const dataset of reference.datasets) {
  const Storage = dataset.storage === "float32" ? Float32Array : Float64Array;
  const input = {
    time: Float64Array.from(dataset.time),
    pixelFrames: {
      width: dataset.width,
      height: dataset.height,
      values: Storage.from(dataset.values, number),
      errors: Storage.from(dataset.errors, number),
      pipelineMask: dataset.pipelineMask,
      column: dataset.column,
      row: dataset.row,
      cadenceRows: Uint32Array.from(dataset.time, (_, index) => index),
    },
  };
  for (const fixture of dataset.cases) {
    test(`exact native SAP source arithmetic: ${dataset.storage}/${fixture.aperture}/${fixture.method}`, () => {
      const result = extractSapLightCurve(input, {
        aperture_mask: fixture.aperture as SapMask,
        flux_method: fixture.method as SapFluxMethod,
      });
      for (const field of ["flux", "fluxError", "centroidCol", "centroidRow"] as const) {
        expect(Array.from(result[field])).toEqual(fixture[field].map(number));
      }
    });
  }
}
