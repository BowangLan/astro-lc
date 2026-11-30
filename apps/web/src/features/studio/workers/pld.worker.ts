import type { FitsObservation } from "../model/fits";
import { alignCurveToObservation, observationTimeMetadata } from "../model/studio-curve-adapter";
import type { PldWorkerRequest, PldWorkerResponse } from "./pld-worker-protocol";
import { createStudioAstroEngine } from "./studio-astro-engine";
import { curveTransferBuffers } from "./curve-transfers";

const engine = createStudioAstroEngine();
let observation: FitsObservation | null = null;
let jobs = Promise.resolve();

self.onmessage = ({ data }: MessageEvent<PldWorkerRequest>) => {
  if (data.type === "initialize") {
    observation = data.observation;
    return;
  }
  const input = observation;
  jobs = jobs.then(async () => {
    const { id, key, pixels } = data;
    try {
      if (!input) throw new Error("The pixel observation is not available.");
      const { result, provenance } = await engine.run("correctors.pld", {
        input: { time: input.time, pixelFrames: input.pixelFrames, mission: input.mission },
        aperturePixels: pixels,
        timeMetadata: observationTimeMetadata(input),
        fluxUnit: input.pixelFrames?.unit,
      });
      const aligned = alignCurveToObservation(result.curve, input.time);
      const response: PldWorkerResponse = {
        type: "result",
        id,
        key,
        ...aligned,
        warnings: result.diagnostics.warnings,
        curve: result.curve,
        execution: [provenance],
      };
      const transfer = new Set(curveTransferBuffers(result.curve));
      transfer.add(aligned.flux.buffer);
      if (aligned.fluxError) transfer.add(aligned.fluxError.buffer);
      self.postMessage(response, { transfer: [...transfer] });
    } catch (error) {
      const response: PldWorkerResponse = {
        type: "error",
        id,
        key,
        message: error instanceof Error ? error.message : "PLD could not correct this aperture.",
      };
      self.postMessage(response);
    }
  });
};
