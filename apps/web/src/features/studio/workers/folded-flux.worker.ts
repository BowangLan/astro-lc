import { computeFoldedFlux } from "../computation/folded-flux-computation";
import type { FoldedFluxRequest, FoldedFluxResult } from "../computation/folded-flux-computation";
import { createStudioAstroEngine } from "./studio-astro-engine";

export type FoldedFluxResponse = { result: FoldedFluxResult } | { error: string };
const engine = createStudioAstroEngine();
let jobs = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<FoldedFluxRequest>) => {
  jobs = jobs.then(async () => {
    try {
      const result = await computeFoldedFlux(engine, data);
      self.postMessage({ result } satisfies FoldedFluxResponse);
    } catch (cause) {
      self.postMessage({
        error: cause instanceof Error ? cause.message : String(cause),
      } satisfies FoldedFluxResponse);
    }
  });
};
