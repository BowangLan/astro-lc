import type { AstroExecutionProvenance } from "@/lib/astro/engine/astro-engine-types";
import type { AstroEngine } from "@/lib/astro/engine/astro-engine";
import type { FluxInput, FoldedFlux } from "@/lib/lightcurve/light-curve-data";
import type { BinnedLightCurve } from "@/lib/lightcurve/bin/bin-lightcurve";

export interface FoldedFluxRequest {
  input: FluxInput;
  period: number;
  epoch: number;
  binMinutes: number | null;
}
export interface FoldedFluxResult {
  folded: FoldedFlux;
  binned: BinnedLightCurve | null;
  execution: AstroExecutionProvenance[];
}

/** Folding and resampling use selected engine implementations in a browser worker. */
export async function computeFoldedFlux(
  engine: AstroEngine,
  request: FoldedFluxRequest,
): Promise<FoldedFluxResult> {
  const { result: folded, provenance: foldExecution } = await engine.run("lightcurve.fold", {
    input: request.input,
    period: request.period,
    epoch: request.epoch,
  });
  const binExecution =
    request.binMinutes === null
      ? null
      : await engine.run("lightcurve.bin", { input: folded, binSize: request.binMinutes / 1440 });
  return {
    folded,
    binned: binExecution?.result ?? null,
    execution: [foldExecution, ...(binExecution ? [binExecution.provenance] : [])],
  };
}
