import { expect, test } from "bun:test";
import reference from "./fixtures/sff-thruster-reference.json";
import {
  computeWindowPoints,
  findThrusterFirings,
  fitGaussian1dLM,
} from "../src/lib/correctors/sffcorrector/sff-numerics";

for (const fixture of reference.cases) {
  test(`Gaussian uses native MINPACK basin and stopping rule: ${fixture.id}`, () => {
    const { histogram } = fixture;
    const x = Float64Array.from(
      { length: histogram.length },
      (_, i) => histogram.start + i * histogram.step,
    );
    const density = new Float64Array(histogram.length);
    for (const [index, value] of histogram.nonzeroDensity) density[index] = value;
    const actual = fitGaussian1dLM(x, density, Float64Array.from(density, Math.sqrt));
    // Fitter parameters can retain libm last-bit differences. The actual
    // scientific decisions below must match native index arrays exactly.
    expect(Math.abs(actual.amplitude / fixture.gaussian[0] - 1)).toBeLessThan(1e-7);
    expect(Math.abs(actual.mean - fixture.gaussian[1])).toBeLessThan(1e-8);
    expect(Math.abs(actual.stddev / fixture.gaussian[2] - 1)).toBeLessThan(1e-7);
  });

  test(`native thruster clusters and resulting windows are exact: ${fixture.id}`, () => {
    const indices = findThrusterFirings(fixture.arclength).flatMap((selected, i) =>
      selected ? [i] : [],
    );
    expect(indices).toEqual(fixture.thrusterIndices);
    expect(
      computeWindowPoints(
        fixture.centroidCol,
        fixture.centroidRow,
        fixture.config.windows,
        Float64Array.from(fixture.arclength),
        fixture.config.breakindex,
      ),
    ).toEqual(fixture.windowPoints);
  });
}

test("Gaussian standard-deviation bounds clamp instead of reflecting negative proposals", () => {
  const fit = fitGaussian1dLM([-0.1, 0, 0.1], [0, 1, 0], undefined, {
    amplitude: 1,
    mean: 0,
    stddev: -0.01,
  });
  expect(fit.stddev).toBe(1.1754943508222875e-38);
});

test("Gaussian rejects nonfinite fitting samples", () => {
  expect(() => fitGaussian1dLM([0, 1, 2], [1, NaN, 3])).toThrow("finite");
});
