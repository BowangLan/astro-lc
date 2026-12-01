import { computePeriodAnalysis } from "../computation/period-computation";
import type { PeriodAnalysisRequest, PeriodAnalysisResponse } from "./period-analysis-protocol";
import { createStudioAstroEngine } from "./studio-astro-engine";

const engine = createStudioAstroEngine();
let jobs = Promise.resolve();

async function analyze(data: PeriodAnalysisRequest) {
  let response: PeriodAnalysisResponse;
  try {
    const { result, provenance, preprocessing, trace } = await computePeriodAnalysis(
      engine,
      data.input,
      data.options,
      data.captureStages,
    );
    response = { id: data.id, result, provenance, preprocessing, ...(trace ? { trace } : {}) };
  } catch (error) {
    response = {
      id: data.id,
      error: error instanceof Error ? error.message : "Period search failed.",
    };
  }
  if ("error" in response) {
    self.postMessage(response);
    return;
  }
  // Engine results own their buffers; transferring them does not detach runtime data.
  const result = response.result;
  const transfers = new Set([
    result.curve.time.buffer,
    result.curve.flux.buffer,
    result.curve.sourceIndices.buffer,
    result.period.buffer,
    result.power.buffer,
    result.transitTime.buffer,
    result.duration.buffer,
  ]);
  if (result.curve.fluxError) transfers.add(result.curve.fluxError.buffer);
  self.postMessage(response, { transfer: [...transfers] });
}

self.onmessage = ({ data }: MessageEvent<PeriodAnalysisRequest>) => {
  // Queue the entire pipeline so async runtimes cannot interleave stages from different jobs.
  jobs = jobs
    .then(() => analyze(data))
    .catch((error) => {
      self.postMessage({
        id: data.id,
        error: error instanceof Error ? error.message : "Period search failed.",
      } satisfies PeriodAnalysisResponse);
    });
};
