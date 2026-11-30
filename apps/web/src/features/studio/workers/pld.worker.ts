import type { FitsObservation } from "../model/fits";
import { extractPldFlux } from "../../../lib/correctors/pldcorrector/pldcorrector";
import type { PldWorkerRequest, PldWorkerResponse } from "./pld-worker-protocol";

let observation: FitsObservation | null = null;

self.onmessage = ({ data }: MessageEvent<PldWorkerRequest>) => {
  if (data.type === "initialize") {
    observation = data.observation;
    return;
  }
  const { id, key, pixels } = data;
  try {
    if (!observation) throw new Error("The pixel observation is not available.");
    const { flux, fluxError, diagnostics } = extractPldFlux(observation, pixels);
    const response: PldWorkerResponse = {
      type: "result",
      id,
      key,
      flux,
      fluxError,
      warnings: diagnostics.warnings,
    };
    const transfer = [flux.buffer];
    if (fluxError) transfer.push(fluxError.buffer);
    self.postMessage(response, { transfer: [...new Set(transfer)] });
  } catch (error) {
    const response: PldWorkerResponse = {
      type: "error",
      id,
      key,
      message: error instanceof Error ? error.message : "PLD could not correct this aperture.",
    };
    self.postMessage(response);
  }
};
