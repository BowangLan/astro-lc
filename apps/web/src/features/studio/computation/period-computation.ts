import type { AstroEngine } from "../../../lib/astro/engine/astro-engine";
import type {
  AstroExecutionProvenance,
  AstroPeriodogramResult,
} from "../../../lib/astro/engine/astro-engine-types";
import type { FluxInput } from "../../../lib/lightcurve/light-curve-data";
import type { PeriodSearchOptions } from "../../../lib/periodogram/period-search/period-search-types";
import { validatePeriodSearchInput } from "../../../lib/periodogram/period-search/period-search-validation";

export interface ComputedPeriodAnalysis {
  result: AstroPeriodogramResult;
  provenance: AstroExecutionProvenance;
  preprocessing: readonly AstroExecutionProvenance[];
}

/** Each stage uses the selected implementation; preprocessing is never hidden in a period search. */
export async function computePeriodAnalysis(
  engine: AstroEngine,
  input: FluxInput,
  settings: PeriodSearchOptions,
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
  const { result, provenance } = await engine.run(
    method === "bls" ? "periodogram.bls" : "periodogram.lomb-scargle",
    { input: curve, options: { ...options, flatten: false } },
  );
  return { result, provenance, preprocessing };
}
