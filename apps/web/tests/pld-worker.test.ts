import { expect, test } from "bun:test";
import reference from "./fixtures/pld-reference.json";
import type { FitsObservation } from "../src/features/studio/model/fits";
import type { PldWorkerResponse } from "../src/features/studio/workers/pld-worker-protocol";

test("the actual PLD worker returns a transferred corrected curve and preserves input images", async () => {
  const dataset = reference.datasets.find(({ mission }) => mission === "TESS")!;
  const fixture = dataset.cases.find(({ name }) => name === "defaults")!;
  const values = Float32Array.from(dataset.values);
  const observation: FitsObservation = {
    target: "Worker Test",
    mission: "TESS",
    time: Float64Array.from(dataset.time),
    timeLabel: "Time (days)",
    series: [],
    quality: null,
    aperture: null,
    pixelFrames: {
      width: dataset.width,
      height: dataset.height,
      unit: "e-/s",
      values,
      errors: Float32Array.from(dataset.errors),
      cadenceRows: Uint32Array.from(dataset.time, (_, index) => index),
      median: new Float64Array(dataset.width * dataset.height),
      min: 0,
      max: 10000,
    },
  };
  const worker = new Worker(
    new URL("../src/features/studio/workers/pld.worker.ts", import.meta.url),
  );
  try {
    const response = await new Promise<PldWorkerResponse>((resolve, reject) => {
      worker.onmessage = ({ data }) => resolve(data);
      worker.onerror = (event) => reject(new Error(event.message));
      worker.postMessage({ type: "initialize", observation });
      worker.postMessage({
        type: "extract",
        id: 1,
        key: "aperture",
        pixels: fixture.aperturePixels,
      });
    });
    expect(response.type).toBe("result");
    if (response.type !== "result") throw new Error(response.message);
    expect(response.id).toBe(1);
    expect(response.flux).toBeInstanceOf(Float64Array);
    expect(
      Math.max(...fixture.flux.map((value, index) => Math.abs(response.flux[index] - value!))),
    ).toBeLessThan(0.003);
    expect(values.byteLength).toBe(dataset.values.length * Float32Array.BYTES_PER_ELEMENT);
    expect(Array.from(values)).toEqual(dataset.values);
  } finally {
    worker.terminate();
  }
}, 10000);
