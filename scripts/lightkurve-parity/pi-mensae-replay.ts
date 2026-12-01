/** Actual Studio FITS -> period/preprocessing -> fold/bin workers, without a browser mock. */
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { basename } from "node:path";
import { loadFits } from "../../apps/web/src/features/studio/workers/load-fits";
import { processLayerFlux } from "../../apps/web/src/features/studio/model/layer-snapshot";
import {
  analysisFluxInput,
  defaultPeriodAnalysis,
} from "../../apps/web/src/features/studio/model/period-analysis";
import { piMensaeTutorialSettings } from "../../apps/web/src/features/studio/model/folded-flux-settings";
import type {
  PeriodAnalysisRequest,
  PeriodAnalysisResponse,
} from "../../apps/web/src/features/studio/workers/period-analysis-protocol";
import type { FoldedFluxRequest } from "../../apps/web/src/features/studio/computation/folded-flux-computation";
import type { FoldedFluxResponse } from "../../apps/web/src/features/studio/workers/folded-flux.worker";
import { canonicalTypeScriptOutput } from "../astro-benchmark/typescript-validation";

const [fitsPath, outputPath] = process.argv.slice(2);
if (!fitsPath || !outputPath) throw new Error("Usage: bun pi-mensae-replay.ts FITS OUTPUT.json");
const periodWorker = new Worker(
  new URL("../../apps/web/src/features/studio/workers/period-analysis.worker.ts", import.meta.url),
);
const foldWorker = new Worker(
  new URL("../../apps/web/src/features/studio/workers/folded-flux.worker.ts", import.meta.url),
);
try {
  const observation = await loadFits(
    new File([readFileSync(fitsPath)], basename(fitsPath)),
    new AbortController().signal,
  );
  if (!observation) throw new Error("Pi Mensae FITS worker returned no observation.");
  const pdc = observation.series.find((series) => series.name === "PDCSAP_FLUX");
  if (!pdc) throw new Error("Pi Mensae observation has no PDCSAP_FLUX.");
  const settings = piMensaeTutorialSettings(defaultPeriodAnalysis);
  const layer = processLayerFlux(
    observation,
    pdc,
    settings.hideFlagged,
    false,
    settings.qualityBitmask,
  );
  const input = analysisFluxInput(layer.processed.curve, observation);
  const response = await new Promise<PeriodAnalysisResponse>((resolve, reject) => {
    periodWorker.onmessage = ({ data }) => resolve(data);
    periodWorker.onerror = (event) => reject(new Error(event.message));
    periodWorker.postMessage({
      id: 1,
      input,
      options: settings.search,
      captureStages: true,
    } satisfies PeriodAnalysisRequest);
  });
  if ("error" in response) throw new Error(response.error);
  if (!response.trace)
    throw new Error("Studio worker did not return its actual intermediate stages.");
  const foldedResponse = await new Promise<FoldedFluxResponse>((resolve, reject) => {
    foldWorker.onmessage = ({ data }) => resolve(data);
    foldWorker.onerror = (event) => reject(new Error(event.message));
    foldWorker.postMessage({
      input: response.result.curve,
      period: settings.customPeriod!,
      epoch: settings.customEpoch!,
      binMinutes: settings.binMinutes!,
    } satisfies FoldedFluxRequest);
  });
  if ("error" in foldedResponse) throw new Error(foldedResponse.error);
  const output = { ...response.trace, ...foldedResponse.result };
  const paths = [
    "./pi-mensae-replay.ts",
    "../astro-benchmark/typescript-validation.ts",
    "../../apps/web/src/features/studio/computation/period-computation.ts",
    "../../apps/web/src/features/studio/computation/folded-flux-computation.ts",
    "../../apps/web/src/features/studio/workers/period-analysis.worker.ts",
    "../../apps/web/src/features/studio/workers/folded-flux.worker.ts",
    "../../apps/web/src/lib/lightcurve/flatten/flatten-lightcurve.ts",
    "../../apps/web/src/lib/lightcurve/fold/fold-lightcurve.ts",
    "../../apps/web/src/lib/lightcurve/fold/fold-time-arithmetic.ts",
    "../../apps/web/src/lib/lightcurve/bin/bin-lightcurve.ts",
    "../../apps/web/src/lib/lightcurve/selection/select-lightcurve.ts",
    "../../apps/web/src/lib/lightcurve/outliers/remove-outliers.ts",
  ];
  const sources = paths.map((path) => ({
    path,
    sha256: createHash("sha256")
      .update(readFileSync(new URL(path, import.meta.url)))
      .digest("hex"),
  }));
  writeFileSync(
    outputPath,
    JSON.stringify({
      schemaVersion: 1,
      caseId: "transit-pi-mensae-tutorial",
      status: "ok",
      provider: {
        id: "studio-worker",
        version: createHash("sha256").update(JSON.stringify(sources)).digest("hex"),
        runtime: `Bun ${process.versions.bun}`,
        sources,
      },
      settings,
      preprocessing: response.preprocessing,
      provenance: response.provenance,
      validationOutput: canonicalTypeScriptOutput("workflow.transit", output),
    }) + "\n",
  );
} finally {
  periodWorker.terminate();
  foldWorker.terminate();
}
