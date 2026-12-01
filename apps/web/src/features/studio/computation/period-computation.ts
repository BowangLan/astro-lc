import type { AstroEngine } from "../../../lib/astro/engine/astro-engine";
import type {
  AstroExecutionProvenance,
  AstroPeriodogramResult,
} from "../../../lib/astro/engine/astro-engine-types";
import type { FluxInput } from "../../../lib/lightcurve/light-curve-data";
import type { PeriodSearchOptions } from "../../../lib/periodogram/period-search/period-search-types";
import { validatePeriodSearchInput } from "../../../lib/periodogram/period-search/period-search-validation";
import { selectLightCurve } from "../../../lib/lightcurve/selection/select-lightcurve";

export interface ComputedPeriodAnalysis {
  result: AstroPeriodogramResult;
  provenance: AstroExecutionProvenance;
  preprocessing: readonly AstroExecutionProvenance[];
  trace?: PeriodAnalysisTrace;
}

/** Optional, actual intermediate outputs. Never recomputed by a debug inspector. */
export interface PeriodAnalysisTrace {
  input: FluxInput;
  flattened: FluxInput;
  masked: FluxInput;
  clipped: FluxInput;
}

/** Each stage uses the selected implementation; preprocessing is never hidden in a period search. */
export async function computePeriodAnalysis(
  engine: AstroEngine,
  input: FluxInput,
  settings: PeriodSearchOptions,
  captureStages = false,
): Promise<ComputedPeriodAnalysis> {
  validatePeriodSearchInput(input);
  const { method, ...options } = settings;
  const preprocessing: AstroExecutionProvenance[] = [];
  let curve = input;
  if (options.flatten) {
    const flattened = await engine.run("lightcurve.flatten", {
      input: curve,
      options: { windowLength: options.windowLength },
    });
    curve = flattened.result.curve;
    preprocessing.push(flattened.provenance);
  }
  const flattened = curve;
  const masked = selectLightCurve(flattened, options.excludeTimeRanges);
  curve = selectLightCurve(masked, [], options.outlierSigma);
  const { result, provenance } = await engine.run(
    method === "bls" ? "periodogram.bls" : "periodogram.lomb-scargle",
    {
      input: curve,
      options: {
        ...options,
        flatten: false,
        excludeTimeRanges: undefined,
        outlierSigma: undefined,
      },
    },
  );
  return {
    result,
    provenance,
    preprocessing,
    ...(captureStages ? { trace: { input, flattened, masked, clipped: curve } } : {}),
  };
}
