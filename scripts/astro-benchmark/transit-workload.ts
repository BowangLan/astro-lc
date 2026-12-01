import { flattenLightCurve } from "../../apps/web/src/lib/lightcurve/flatten/flatten-lightcurve";
import { selectLightCurve } from "../../apps/web/src/lib/lightcurve/selection/select-lightcurve";
import { foldLightCurve } from "../../apps/web/src/lib/lightcurve/fold/fold-lightcurve";
import { binLightCurve } from "../../apps/web/src/lib/lightcurve/bin/bin-lightcurve";
import type { FluxInput } from "../../apps/web/src/lib/lightcurve/light-curve-data";

export interface TransitWorkloadOptions {
  windowLength: number;
  excludeTimeRanges: readonly (readonly [number, number])[];
  outlierSigma: number;
  period: number;
  epoch: number;
  binSize: number;
}

/** Benchmark composition of production APIs, with all tutorial processing inside timing.
 * Studio parity separately exercises the actual worker orchestration of these operations.
 */
export function runTransitWorkload(input: FluxInput, options: TransitWorkloadOptions) {
  const flattened = flattenLightCurve(input, { windowLength: options.windowLength }).curve;
  const masked = selectLightCurve(flattened, options.excludeTimeRanges);
  const clipped = selectLightCurve(masked, [], options.outlierSigma);
  const folded = foldLightCurve(clipped, options.period, options.epoch);
  const binned = binLightCurve(folded, options.binSize);
  return { flattened, masked, clipped, folded, binned };
}
