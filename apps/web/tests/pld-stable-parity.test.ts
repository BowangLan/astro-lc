import { expect, test } from "bun:test";
import reference from "./fixtures/pld-stable-reference.json";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { extractPldFlux } from "../src/lib/correctors/pldcorrector/pldcorrector";
import type { PldOptions } from "../src/lib/correctors/pldcorrector/pld-types";

const observation: FitsObservation = {
  target: "Well-Conditioned K2 Reference",
  mission: reference.mission,
  time: Float64Array.from(reference.time),
  timeLabel: "Time (days)",
  series: [],
  quality: null,
  aperture: null,
  pixelFrames: {
    width: reference.width,
    height: reference.height,
    unit: "e-/s",
    values: Float64Array.from(reference.values),
    errors: Float64Array.from(reference.errors),
    cadenceRows: Uint32Array.from(reference.time, (_, index) => index),
    pipelineMask: Array.from({ length: reference.width * reference.height }, (_, index) =>
      reference.pipelinePixels.includes(index),
    ),
    median: new Float64Array(reference.width * reference.height),
    min: Math.min(...reference.values),
    max: Math.max(...reference.values),
  },
};

test("K2 reference has enough source pixels and a stable upstream randomized solution", () => {
  expect(reference.cases[0].aperturePixels.length).toBeGreaterThan(16);
  expect(Math.max(...reference.seedMaxDifferences)).toBeLessThan(0.001);
});

for (const fixture of reference.cases) {
  test(`matches upstream default multi-order K2: ${fixture.name}`, () => {
    const result = extractPldFlux(observation, undefined, fixture.options as PldOptions);
    expect(result.diagnostics.order).toBe(3);
    expect(result.diagnostics.components).toBe(16);
    expect(result.diagnostics.aperturePixels).toEqual(fixture.aperturePixels);
    expect(result.diagnostics.pldPixels).toEqual(fixture.pldPixels);
    expect(result.diagnostics.backgroundPixels).toEqual(fixture.backgroundPixels);
    // Absolute detector units; the 10,000 e-/s baseline does not scale tolerance.
    expect(
      Math.max(...fixture.flux.map((value, index) => Math.abs(result.flux[index] - value!))),
    ).toBeLessThan(0.001);
    expect(
      Math.max(
        ...fixture.fluxError.map((value, index) => Math.abs(result.fluxError[index] - value!)),
      ),
    ).toBeLessThan(1e-8);
  });
}
