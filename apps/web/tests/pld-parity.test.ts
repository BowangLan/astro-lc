import { expect, test } from "bun:test";
import reference from "./fixtures/pld-reference.json";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { extractPldFlux } from "../src/lib/correctors/pldcorrector/pldcorrector";
import type { PldOptions } from "../src/lib/correctors/pldcorrector/pld-types";
import { float32PopulationStd } from "../src/lib/correctors/pldcorrector/pld-numerics";

for (const dataset of reference.datasets) {
  const observation: FitsObservation = {
    target: "PLD Reference",
    mission: dataset.mission,
    time: Float64Array.from(dataset.time),
    timeLabel: "Time (days)",
    series: [],
    quality: null,
    aperture: null,
    pixelFrames: {
      width: dataset.width,
      height: dataset.height,
      unit: "e-/s",
      values: Float64Array.from(dataset.values),
      errors: Float64Array.from(dataset.errors),
      cadenceRows: Uint32Array.from(dataset.time, (_, index) => index),
      pipelineMask: Array.from({ length: dataset.width * dataset.height }, (_, index) =>
        dataset.pipelinePixels.includes(index),
      ),
      median: new Float64Array(dataset.width * dataset.height),
      min: Math.min(...dataset.values),
      max: Math.max(...dataset.values),
    },
  };
  for (const fixture of dataset.cases) {
    const claim =
      fixture.comparison === "rank-sensitive"
        ? "reports numerical sensitivity in the upstream rank-deficient case"
        : "matches upstream PLDCorrector";
    test(`${claim}: ${dataset.mission}/${fixture.name}`, () => {
      const Storage = fixture.storage === "float32" ? Float32Array : Float64Array;
      const input = {
        ...observation,
        pixelFrames: {
          ...observation.pixelFrames!,
          values: Storage.from(dataset.values),
          errors: Storage.from(dataset.errors),
        },
      };
      const calculate = () =>
        extractPldFlux(input, fixture.pixels ?? undefined, {
          ...fixture.options,
          random_seed: 42,
        } as PldOptions);
      if (fixture.error) {
        expect(calculate).toThrow();
        return;
      }
      const result = calculate();
      expect(result.diagnostics.aperturePixels).toEqual(fixture.aperturePixels);
      expect(result.diagnostics.pldPixels).toEqual(fixture.pldPixels);
      expect(result.diagnostics.backgroundPixels).toEqual(fixture.backgroundPixels);
      // Absolute e-/s comparison, not a tolerance scaled by the large flux baseline.
      const maxFluxError = Math.max(
        ...fixture.flux.map((value, index) => Math.abs(result.flux[index] - value!)),
      );
      if (fixture.comparison === "rank-sensitive") {
        // Upstream also changes by several e-/s after 1e-13 pixel perturbations:
        // its null PCA basis is fed into nonlinear products. This is deliberately
        // NOT a pointwise parity claim. Stable default K2 cases are tested separately.
        expect(result.diagnostics.warnings.length).toBeGreaterThan(0);
        expect(result.diagnostics.order).toBe(3);
        expect(result.diagnostics.components).toBe(16);
      } else {
        expect(maxFluxError).toBeLessThan(fixture.storage === "float32" ? 0.003 : 0.001);
      }
      if ("propagate_errors" in fixture.options && fixture.options.propagate_errors) {
        // Both implementations use 100 independent Gaussian draws. Their random
        // streams differ, so compare the Monte Carlo scale rather than sample bits.
        const mean = (values: ArrayLike<number | null>) =>
          Array.from(values).reduce<number>((sum, value) => sum + (value ?? 0), 0) / values.length;
        const ratio = mean(result.diagnostics.modelError) / mean(fixture.modelError);
        expect(ratio).toBeGreaterThan(0.7);
        expect(ratio).toBeLessThan(1.3);
      } else {
        result.fluxError.forEach((value, index) =>
          expect(value).toBeCloseTo(
            fixture.fluxError[index]!,
            fixture.storage === "float32" ? 5 : 8,
          ),
        );
      }
    });
  }
}

test("preserves upstream float32 prior precision at a high flux baseline", () => {
  const dataset = reference.datasets.find(({ mission }) => mission === "TESS")!;
  const fixture = reference.highBaseline;
  expect(Math.fround(float32PopulationStd(Float64Array.from(fixture.rawFlux)) * 10)).toBe(
    fixture.priorSigma,
  );
  const result = extractPldFlux({
    mission: "TESS",
    time: Float64Array.from(dataset.time),
    pixelFrames: {
      width: dataset.width,
      height: dataset.height,
      values: Float32Array.from(dataset.values, (value) => value + fixture.offset),
      errors: Float32Array.from(dataset.errors),
      cadenceRows: Uint32Array.from(dataset.time, (_, index) => index),
    },
  });
  expect(result.diagnostics.aperturePixels).toEqual(fixture.case.aperturePixels);
  const maxError = Math.max(
    ...result.flux.map((value, i) => Math.abs(value - fixture.case.flux[i]!)),
  );
  // Source float32 aperture sums near 9e7 e-/s resolve only 8 e-/s. Priors must
  // match exactly; corrected output is bounded to a quarter of that source ULP,
  // rather than claiming millielectron precision from quantized inputs.
  const sourceUlp = 2 ** (Math.floor(Math.log2(Math.abs(fixture.rawFlux[0]!))) - 23);
  expect(maxError).toBeLessThan(sourceUlp / 4);
});
