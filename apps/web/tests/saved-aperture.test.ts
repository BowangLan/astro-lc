import { describe, expect, test } from "bun:test";
import {
  createThresholdMask,
  evaluateThresholdMask,
} from "../src/lib/photometry/sap/sap-photometry";
import type { FitsObservation, FitsPixelFrames } from "../src/features/studio/model/fits";
import {
  defaultLayerConfig,
  sapPreviewConfig,
  summarizeLayerConfig,
} from "../src/features/studio/model/light-curve-layer";
import {
  resolveMaskPresetPixels,
  snapshotApertureIntoConfig,
  summarizeAperture,
  summarizeApertureOrigin,
} from "../src/features/studio/model/saved-aperture";

function makeFrames(overrides: Partial<FitsPixelFrames> = {}): FitsPixelFrames {
  // 5x5 stamp with a central bright star at (2, 2) -> index 12 and a corner star at (0, 0) -> index 0.
  const width = 5;
  const height = 5;
  const size = width * height;
  const median = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    median[i] = 10 + (i % 3); // background 10, 11, 12 -> median 11, MAD 1
  }
  median[12] = 200;
  median[7] = 80;
  median[11] = 80;
  median[13] = 80;
  median[17] = 80;
  median[0] = 300; // disconnected bright corner pixel

  const values = new Float64Array(size);
  values.set(median);

  return {
    width,
    height,
    unit: "e-/s",
    values,
    errors: new Float64Array(size).fill(1),
    pipelineMask: Array.from({ length: size }, (_, i) => [7, 11, 12, 13, 17].includes(i)),
    cadenceRows: Uint32Array.of(0),
    median,
    min: 10,
    max: 300,
    ...overrides,
  };
}

function makeObservation(frames: FitsPixelFrames | null = makeFrames()): FitsObservation {
  return {
    target: "Aperture Test Target",
    mission: "Kepler",
    time: Float64Array.of(100),
    timeLabel: "Time (days)",
    series: [{ name: "SAP_FLUX", unit: "e-/s", flux: Float64Array.of(500) }],
    quality: { name: "QUALITY", flags: Float64Array.of(0) },
    aperture: null,
    pixelFrames: frames,
  };
}

describe("evaluateThresholdMask", () => {
  test("computes robust MAD statistics, cutoff, mask, and sorted indices matching createThresholdMask", () => {
    const frames = makeFrames();
    const centerStats = evaluateThresholdMask(frames.median, 5, 5, 3, "center", false);
    const centerMask = createThresholdMask(frames.median, 5, 5, 3, "center", false);

    expect(centerStats.mask).toEqual(centerMask);
    expect(centerStats.median).toBe(11);
    expect(centerStats.mad).toBe(1);
    expect(centerStats.sigmaScale).toBeCloseTo(1.4826, 12);
    expect(centerStats.cutoff).toBeCloseTo(11 + 1.4826 * 3, 12);
    // Corner pixel 0 is above cutoff but disconnected from center component [7, 11, 12, 13, 17].
    expect(centerStats.indices).toEqual([7, 11, 12, 13, 17]);

    const allStats = evaluateThresholdMask(frames.median, 5, 5, 3, null, false);
    expect(allStats.mask).toEqual(createThresholdMask(frames.median, 5, 5, 3, null, false));
    expect(allStats.indices).toEqual([0, 7, 11, 12, 13, 17]);

    const cornerStats = evaluateThresholdMask(frames.median, 5, 5, 3, [0, 0], false);
    expect(cornerStats.indices).toEqual([0]);
  });

  test("preserves float32 rounding and handles empty selections and NaN pixels", () => {
    const frames = makeFrames();
    frames.median[24] = NaN;
    const f32Stats = evaluateThresholdMask(frames.median, 5, 5, 3, "center", true);
    expect(f32Stats.mask).toEqual(createThresholdMask(frames.median, 5, 5, 3, "center", true));
    expect(f32Stats.sigmaScale).toBe(Math.fround(1.4826 * f32Stats.mad));
    expect(f32Stats.cutoff).toBe(
      Math.fround(Math.fround(f32Stats.sigmaScale * 3) + f32Stats.median),
    );

    const emptyStats = evaluateThresholdMask(frames.median, 5, 5, 1e6, "center", false);
    expect(emptyStats.indices).toEqual([]);
    expect(emptyStats.mask.every((on) => !on)).toBe(true);
  });

  test("validates dimensions, length, threshold, and reference pixel", () => {
    const img = new Float64Array(4);
    expect(() => evaluateThresholdMask(img, 0, 2)).toThrow();
    expect(() => evaluateThresholdMask(img, 3, 2)).toThrow();
    expect(() => evaluateThresholdMask(img, 2, 2, Number.NaN)).toThrow();
    expect(() => evaluateThresholdMask(Float64Array.of(10, 0, 0, 0), 2, 2, 0, [NaN, 0])).toThrow();
  });
});

describe("resolveMaskPresetPixels", () => {
  test("resolves pipeline, threshold, background, all, empty, and default presets", () => {
    const frames = makeFrames();
    expect(resolveMaskPresetPixels(frames, "pipeline")).toEqual([7, 11, 12, 13, 17]);
    expect(resolveMaskPresetPixels(frames, "default")).toEqual([7, 11, 12, 13, 17]);
    expect(
      resolveMaskPresetPixels(frames, "threshold", { threshold: 3, referencePixel: "center" }),
    ).toEqual([7, 11, 12, 13, 17]);
    expect(
      resolveMaskPresetPixels(frames, "threshold", { threshold: 3, referencePixel: null }),
    ).toEqual([0, 7, 11, 12, 13, 17]);
    expect(resolveMaskPresetPixels(frames, "all")).toHaveLength(25);
    expect(resolveMaskPresetPixels(frames, "empty")).toEqual([]);
    expect(resolveMaskPresetPixels(frames, "background").length).toBeGreaterThan(0);
  });

  test("returns [] safely when pipeline mask is empty", () => {
    const emptyPipelineFrames = makeFrames({
      pipelineMask: new Array<boolean>(25).fill(false),
    });
    expect(resolveMaskPresetPixels(emptyPipelineFrames, "pipeline")).toEqual([]);
    // default falls back to threshold when pipeline is empty
    expect(resolveMaskPresetPixels(emptyPipelineFrames, "default")).toEqual([7, 11, 12, 13, 17]);
  });

  test("canonicalizes and range-filters custom pixels", () => {
    const frames = makeFrames();
    expect(
      resolveMaskPresetPixels(frames, "custom", {
        customPixels: [12, -1, 7, 12, 25, 2.5, Number.NaN, 0],
      }),
    ).toEqual([0, 7, 12]);
    expect(resolveMaskPresetPixels(frames, "custom")).toEqual([]);
  });
});

describe("summarizeAperture and summarizeApertureOrigin", () => {
  test("formats threshold, pipeline, and manual origins with singular/plural pixel counts", () => {
    expect(
      summarizeApertureOrigin({
        kind: "threshold",
        threshold: 3,
        referencePixelMode: "center",
        edited: false,
      }),
    ).toBe("3σ MAD (center)");
    expect(
      summarizeApertureOrigin({
        kind: "threshold",
        threshold: 5,
        referencePixelMode: "all",
        edited: true,
      }),
    ).toBe("5σ MAD (all) · edited");
    expect(summarizeApertureOrigin({ kind: "pipeline", edited: false })).toBe("Pipeline");
    expect(summarizeApertureOrigin({ kind: "pipeline", edited: true })).toBe("Pipeline · edited");
    expect(summarizeApertureOrigin({ kind: "manual" })).toBe("Manual");

    expect(
      summarizeAperture({
        id: 1,
        name: "Aperture 1",
        pixels: [12],
        origin: { kind: "manual" },
      }),
    ).toBe("1 pixel · Manual");
    expect(
      summarizeAperture({
        id: 2,
        name: "Aperture 2",
        pixels: [7, 11, 12, 13, 17],
        origin: { kind: "pipeline", edited: true },
      }),
    ).toBe("5 pixels · Pipeline · edited");
  });
});

describe("snapshotApertureIntoConfig", () => {
  test("snapshots canonical custom pixels into SAP, PLD, and TPF-backed SFF configs", () => {
    const obs = makeObservation();
    const aperture = { pixels: [13, 7, 12, 7] };

    const sap = defaultLayerConfig("sap", obs);
    const snappedSap = snapshotApertureIntoConfig(sap, aperture);
    expect(snappedSap).not.toBe(sap);
    expect(snappedSap.apertureMask).toBe("custom");
    expect(snappedSap.customPixels).toEqual([7, 12, 13]);

    const pld = defaultLayerConfig("pld", obs);
    const snappedPld = snapshotApertureIntoConfig(pld, aperture);
    expect(snappedPld.method).toBe("pld");
    expect(snappedPld.apertureMask).toBe("custom");
    expect(snappedPld.customPixels).toEqual([7, 12, 13]);

    const sffTpf = defaultLayerConfig("sff", obs);
    const snappedSffTpf = snapshotApertureIntoConfig(sffTpf, aperture);
    expect(snappedSffTpf.method).toBe("sff");
    expect(snappedSffTpf.apertureMask).toBe("custom");
    expect(snappedSffTpf.customPixels).toEqual([7, 12, 13]);
  });

  test("leaves series-backed SFF config unchanged", () => {
    const obs = makeObservation(null);
    const sffSeries = defaultLayerConfig("sff", obs);
    expect(sffSeries.method).toBe("sff");
    if (sffSeries.method !== "sff") throw new Error("expected sff");
    expect(sffSeries.inputSource).toBe("series");

    const snapped = snapshotApertureIntoConfig(sffSeries, { pixels: [1, 2, 3] });
    expect(snapped).toBe(sffSeries);
  });
});

describe("sapPreviewConfig and summarizeLayerConfig", () => {
  test("builds a canonical SAP preview config", () => {
    expect(sapPreviewConfig([12, 7, 12, 11])).toEqual({
      method: "sap",
      apertureMask: "custom",
      customPixels: [7, 11, 12],
      threshold: 3,
      referencePixelMode: "center",
      referencePixelCol: 0,
      referencePixelRow: 0,
      fluxMethod: "sum",
      centroidMethod: "moments",
    });
  });

  test("includes optional apertureLabel before pixel count in summarizeLayerConfig", () => {
    const config = sapPreviewConfig([7, 11, 12]);
    expect(summarizeLayerConfig(config, 3)).toBe("SAP · sum · moments · 3 Pixels");
    expect(summarizeLayerConfig(config, 3, "Aperture 1")).toBe(
      "SAP · sum · moments · Aperture 1 · 3 Pixels",
    );
    expect(summarizeLayerConfig(config, undefined, "Pipeline Mask")).toBe(
      "SAP · sum · moments · Pipeline Mask",
    );
  });
});
