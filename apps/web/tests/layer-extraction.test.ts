import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { defaultLayerConfig } from "../src/features/studio/model/light-curve-layer";
import type { ActiveLayerConfig } from "../src/features/studio/model/light-curve-layer";
import type { LayerWorkerResponse } from "../src/features/studio/workers/layer-extraction-protocol";

function makeSyntheticObservation(): FitsObservation {
  const n = 200;
  const values = new Float64Array(n * 9);
  const errors = new Float64Array(n * 9).fill(0.5);
  for (let row = 0; row < n; row++) {
    const roll = 0.25 * Math.sin(row * 0.21);
    const stellar = 10000 + 25 * Math.sin(row * 0.03);
    const leftWeight = 0.5 + roll;
    const rightWeight = 0.5 - roll;
    for (let px = 0; px < 9; px++) {
      values[row * 9 + px] = 10 + 0.1 * (px % 3) + 0.03 * Math.sin(row * 0.11 + px);
    }
    values[row * 9 + 4] = stellar * leftWeight * 1.03;
    values[row * 9 + 5] = stellar * rightWeight * 0.97;
    values[row * 9 + 1] = stellar * 0.05;
  }
  const median = new Float64Array(9).fill(10);
  median[4] = 5150;
  median[5] = 4850;
  median[1] = 500;
  return {
    target: "Worker Multi-Method Test",
    mission: "K2",
    time: Float64Array.from({ length: n }, (_, i) => i * 0.02),
    timeLabel: "Time (days)",
    series: [],
    quality: { name: "QUALITY", flags: new Float64Array(n) },
    aperture: null,
    pixelFrames: {
      width: 3,
      height: 3,
      unit: "e-/s",
      values,
      errors,
      pipelineMask: [false, true, false, false, true, true, false, false, false],
      cadenceRows: Uint32Array.from({ length: n }, (_, i) => i),
      median,
      min: 10,
      max: 8000,
    },
  };
}

function runWorkerExtract(
  worker: Worker,
  id: number,
  key: string,
  config: ActiveLayerConfig,
): Promise<LayerWorkerResponse> {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => resolve(data);
    worker.onerror = (event) => reject(new Error(event.message));
    worker.postMessage({ type: "extract", id, key, config });
  });
}

test("layer-extraction.worker executes SAP, PLD, and SFF with all options", async () => {
  const observation = makeSyntheticObservation();
  const worker = new Worker(
    new URL("../src/features/studio/workers/layer-extraction.worker.ts", import.meta.url),
  );
  try {
    worker.postMessage({ type: "initialize", observation });

    const sapConfig = defaultLayerConfig("sap", observation, [1, 4, 5]);
    const sapRes = await runWorkerExtract(worker, 1, "sap", sapConfig);
    expect(sapRes.type).toBe("result");
    if (sapRes.type !== "result") throw new Error(sapRes.message);
    expect(sapRes.flux).toHaveLength(200);
    expect(sapRes.aperturePixels).toEqual([1, 4, 5]);

    const pldBase = defaultLayerConfig("pld", observation, [4, 5]);
    if (pldBase.method !== "pld") throw new Error("expected pld");
    const pldRes = await runWorkerExtract(worker, 2, "pld", {
      ...pldBase,
      pldOrder: 2,
      pcaComponents: 2,
      splineNKnots: 6,
    });
    if (pldRes.type !== "result") throw new Error(pldRes.message);
    expect(pldRes.flux).toHaveLength(200);
    expect(pldRes.flux.every(Number.isFinite)).toBe(true);

    const sffBase = defaultLayerConfig("sff", observation, [1, 4, 5]);
    if (sffBase.method !== "sff") throw new Error("expected sff");
    const sffRes = await runWorkerExtract(worker, 3, "sff", {
      ...sffBase,
      windows: 4,
      bins: 5,
      // The four-day synthetic input needs >=4 time-spline basis terms.
      // Lightkurve rejects the old 1.5-day setting (only two terms).
      timescale: 0.5,
      restoreTrend: true,
    });
    expect(sffRes.type).toBe("result");
    if (sffRes.type !== "result") throw new Error(sffRes.message);
    expect(sffRes.flux).toHaveLength(200);
    expect(sffRes.flux.every(Number.isFinite)).toBe(true);

    const emptySap = defaultLayerConfig("sap", observation);
    if (emptySap.method !== "sap") throw new Error("expected sap");
    const emptyRes = await runWorkerExtract(worker, 4, "empty-sap", {
      ...emptySap,
      apertureMask: "threshold",
      threshold: 1e6,
    });
    expect(emptyRes).toEqual({
      type: "error",
      id: 4,
      key: "empty-sap",
      message: "Warning: aperture mask contains zero pixels.",
    });
  } finally {
    worker.terminate();
  }
}, 10000);
