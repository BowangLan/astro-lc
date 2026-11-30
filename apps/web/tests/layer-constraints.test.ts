import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import {
  evaluateObservationCapabilities,
  validateLayerConfig,
} from "../src/features/studio/model/layer-constraints";
import { defaultLayerConfig } from "../src/features/studio/model/light-curve-layer";

function makeTpfObservation(overrides: Partial<FitsObservation> = {}): FitsObservation {
  const n = 50;
  return {
    target: "Test Target",
    mission: "Kepler",
    time: Float64Array.from({ length: n }, (_, i) => i * 0.02),
    timeLabel: "Time (days)",
    series: [],
    quality: { name: "QUALITY", flags: new Float64Array(n) },
    cadenceno: Int32Array.from({ length: n }, (_, i) => 1000 + i),
    centroids: null,
    metadata: {
      targetId: 6922244,
      telescope: "Kepler",
      obsMode: "long cadence",
      quarter: 4,
      campaign: null,
      channel: 44,
      module: 13,
      output: 4,
      sector: null,
      camera: null,
      ccd: null,
      ra: 290.1,
      dec: 40.5,
      bjdRef: 2454833,
      hasRealCadenceNo: true,
      fastCadence: false,
    },
    aperture: null,
    pixelFrames: {
      width: 3,
      height: 3,
      unit: "e-/s",
      values: new Float32Array(n * 9).fill(100),
      errors: new Float32Array(n * 9).fill(1),
      pipelineMask: [false, false, false, false, true, true, false, false, false],
      cadenceRows: Uint32Array.from({ length: n }, (_, i) => i),
      median: new Float64Array(9).fill(100),
      min: 100,
      max: 100,
    },
    ...overrides,
  };
}

test("Kepler TPF enables SAP, PLD, SFF and evaluates Kepler PRF & CBV constraints", () => {
  const obs = makeTpfObservation();
  const caps = evaluateObservationCapabilities(obs);

  expect(caps.isKeplerOrK2).toBe(true);
  expect(caps.prfChannel).toBe(44);
  expect(caps.prfModuleOutput).toEqual({ module: 13, output: 4 });
  expect(caps.methods.sap.available).toBe(true);
  expect(caps.methods.pld.available).toBe(true);
  expect(caps.methods.sff.available).toBe(true);
  expect(caps.methods.sff.warnings).toHaveLength(0);

  // PRF & CBV pass FITS checks on a complete Kepler TPF, while marked integrationPending.
  expect(caps.methods.prf.fitsCompatible).toBe(true);
  expect(caps.methods.prf.integrationPending).toBe(true);
  expect(caps.methods.prf.available).toBe(false);
  expect(caps.methods.cbv.fitsCompatible).toBe(true);
  expect(caps.methods.cbv.integrationPending).toBe(true);
  expect(caps.methods.cbv.available).toBe(false);
});

test("TESS TPF blocks PRF as Kepler/K2-only and warns on SFF", () => {
  const obs = makeTpfObservation({
    mission: "TESS",
    metadata: {
      targetId: 261136679,
      telescope: "TESS",
      obsMode: null,
      quarter: null,
      campaign: null,
      channel: null,
      module: null,
      output: null,
      sector: 1,
      camera: 1,
      ccd: 2,
      ra: 84.3,
      dec: -80.5,
      bjdRef: 2457000,
      hasRealCadenceNo: true,
      fastCadence: false,
    },
  });
  const caps = evaluateObservationCapabilities(obs);

  expect(caps.isTess).toBe(true);
  expect(caps.methods.prf.fitsCompatible).toBe(false);
  expect(caps.methods.prf.reason).toContain("Kepler and K2");
  expect(caps.methods.sff.available).toBe(true);
  expect(caps.methods.sff.warnings.some((w) => w.includes("TESS"))).toBe(true);
  expect(caps.methods.cbv.fitsCompatible).toBe(true);
});

test("1D LightCurve FITS disables pixel-only methods and enables SFF only when centroids exist", () => {
  const base = makeTpfObservation({
    pixelFrames: null,
    series: [{ name: "SAP_FLUX", unit: "e-/s", flux: new Float64Array(50).fill(500) }],
  });
  const withoutCentroids = evaluateObservationCapabilities(base);
  expect(withoutCentroids.methods.sap.available).toBe(false);
  expect(withoutCentroids.methods.pld.available).toBe(false);
  expect(withoutCentroids.methods.prf.fitsCompatible).toBe(false);
  expect(withoutCentroids.methods.sff.available).toBe(false);

  const withCentroids = evaluateObservationCapabilities({
    ...base,
    centroids: {
      col: new Float64Array(50).fill(1),
      row: new Float64Array(50).fill(2),
      source: "MOM_CENTR",
    },
  });
  expect(withCentroids.methods.sff.available).toBe(true);
});

test("validateLayerConfig enforces pipeline mask, SFF min pixels, and parameter ranges", () => {
  const emptyPipeline = makeTpfObservation({
    pixelFrames: {
      ...makeTpfObservation().pixelFrames!,
      pipelineMask: Array<boolean>(9).fill(false),
    },
  });
  const sapCfg = defaultLayerConfig("sap", emptyPipeline);
  if (sapCfg.method !== "sap") throw new Error("expected sap");
  expect(validateLayerConfig({ ...sapCfg, apertureMask: "pipeline" }, emptyPipeline)).toHaveLength(
    1,
  );

  const sffCfg = defaultLayerConfig("sff", emptyPipeline);
  if (sffCfg.method !== "sff") throw new Error("expected sff");
  expect(
    validateLayerConfig({ ...sffCfg, apertureMask: "custom", customPixels: [4] }, emptyPipeline),
  ).toEqual(expect.arrayContaining([expect.stringContaining("at least 2")]));
  expect(
    validateLayerConfig({ ...sffCfg, windows: 0, bins: 1, timescale: -1 }, emptyPipeline).length,
  ).toBeGreaterThanOrEqual(3);
});
