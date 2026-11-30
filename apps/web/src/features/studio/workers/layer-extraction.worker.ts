import { computeLayerCurve } from "../computation/layer-computation";
import { alignCurveToObservation } from "../model/studio-curve-adapter";
import type { FitsObservation } from "../model/fits";
import type { LayerWorkerRequest, LayerWorkerResponse } from "./layer-extraction-protocol";
import { createStudioAstroEngine } from "./studio-astro-engine";
import { curveTransferBuffers } from "./curve-transfers";

const engine = createStudioAstroEngine();
let observation: FitsObservation | null = null;
let jobs = Promise.resolve();

self.onmessage = ({ data }: MessageEvent<LayerWorkerRequest>) => {
  if (data.type === "initialize") {
    observation = data.observation;
    return;
  }
  // Capture the dataset at dispatch; a later initialization cannot change an
  // already queued job. Serialize multi-operation pipelines as well as runtimes.
  const input = observation;
  jobs = jobs.then(async () => {
    const { id, key, config } = data;
    try {
      if (!input) throw new Error("The observation is not available.");
      const computed = await computeLayerCurve(engine, input, config);
      const aligned = alignCurveToObservation(computed.curve, input.time);
      if (!aligned.flux.some(Number.isFinite)) {
        throw new Error(
          computed.warnings.join(" ") || "Extraction returned no finite flux values.",
        );
      }
      const response: LayerWorkerResponse = {
        type: "result",
        id,
        key,
        ...aligned,
        ...computed,
      };
      const transfer = new Set(curveTransferBuffers(computed.curve));
      transfer.add(aligned.flux.buffer);
      if (aligned.fluxError) transfer.add(aligned.fluxError.buffer);
      self.postMessage(response, { transfer: [...transfer] });
    } catch (error) {
      const response: LayerWorkerResponse = {
        type: "error",
        id,
        key,
        message:
          error instanceof Error
            ? error.message
            : `${config.method.toUpperCase()} extraction failed.`,
      };
      self.postMessage(response);
    }
  });
};
