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
}

/** Folding and resampling use selected engine implementations in a browser worker. */
export async function computeFoldedFlux(
  engine: AstroEngine,
  request: FoldedFluxRequest,
): Promise<FoldedFluxResult> {
  const { result: folded } = await engine.run("lightcurve.fold", {
    input: request.input,
    period: request.period,
    epoch: request.epoch,
  });
  const binned =
    request.binMinutes === null
      ? null
      : (await engine.run("lightcurve.bin", { input: folded, binSize: request.binMinutes / 1440 }))
          .result;
  return { folded, binned };
}
