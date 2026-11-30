import { expect, test } from "bun:test";
import { compareExact } from "../../../scripts/lightkurve-parity/exact-comparison";
import { cartesian, enumerateCases } from "../../../scripts/lightkurve-parity/parity-matrix";
import type { FitsObservation } from "../src/features/studio/model/fits";

test("exact parity detects a one-ULP flux change, lengths, missingness, and infinity signs", () => {
  expect(compareExact([1, NaN, Infinity, -0], [1, "NaN", "+Infinity", 0]).exact).toBe(true);
  const ulp = compareExact([1 + Number.EPSILON], [1]);
  expect(ulp.exact).toBe(false);
  expect(ulp.mismatches).toBe(1);
  expect(ulp.maxAbsoluteError).toBe(Number.EPSILON);
  expect(compareExact([NaN], [0]).exact).toBe(false);
  expect(compareExact([Infinity], ["-Infinity"]).exact).toBe(false);
  expect(compareExact([1, 2], [1]).firstMismatch).toEqual({ index: 1, actual: 2, expected: null });
  expect(compareExact([], [1]).mismatches).toBe(1);
});

test("custom domains enumerate the full Cartesian product without dropping combinations", () => {
  expect([
    ...cartesian({ windows: [1, 4], restoreTrend: [false, true], bins: [3, 5] }),
  ]).toHaveLength(8);
  expect([...cartesian({ windows: [] })]).toEqual([]);
});

test("workflow plan crosses real method options and includes unsupported source combinations", () => {
  const observation: FitsObservation = {
    target: "Parity matrix contract",
    mission: "K2",
    time: new Float64Array(200),
    timeLabel: "days",
    series: [],
    quality: null,
    aperture: null,
    pixelFrames: {
      width: 3,
      height: 3,
      unit: "e-/s",
      values: new Float32Array(1800),
      pipelineMask: [false, false, false, false, true, true, false, false, false],
      cadenceRows: Uint32Array.from({ length: 200 }, (_, i) => i),
      median: new Float64Array(9),
      min: 0,
      max: 0,
    },
  };
  const cases = enumerateCases("tpf", observation, "workflows");
  expect(new Set(cases.map((c) => c.id)).size).toBe(cases.length);
  const sap = cases.filter((c) => c.config.method === "sap");
  expect(
    sap.some(
      (c) =>
        c.config.method === "sap" &&
        c.config.apertureMask === "threshold" &&
        c.config.fluxMethod === "median" &&
        c.config.centroidMethod === "quadratic" &&
        c.config.threshold === 5 &&
        c.config.referencePixelMode === "all",
    ),
  ).toBe(true);
  const smoke = enumerateCases("lc", { ...observation, pixelFrames: null }, "smoke");
  expect(smoke.map((c) => c.config.method)).toEqual(["sap", "pld", "sff"]);
  const custom = enumerateCases("tpf", observation, "smoke", {
    pld: { pldOrder: [1, 2], pcaComponents: [2, 3], sparse: [false, true] },
  });
  expect(custom.filter((c) => c.label === "custom-cartesian")).toHaveLength(8);
});
