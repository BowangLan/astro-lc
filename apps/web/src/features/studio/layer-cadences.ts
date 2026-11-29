import { outlierMask } from "@/lib/lightcurve/outliers/remove-outliers";
import type { Cadence } from "./light-curve-chart";

/** Quality filtering precedes clipping; source cadence indices stay unchanged. */
export function readLayerCadences(
  time: Float64Array,
  fluxAt: (index: number) => number,
  quality?: Float64Array,
  removeOutliers = false,
): Cadence[] {
  const points: Cadence[] = [];
  for (let index = 0; index < time.length; index++) {
    if (quality && quality[index] !== 0) continue;
    const flux = fluxAt(index);
    if (Number.isFinite(flux)) points.push({ index, time: time[index], flux });
  }
  if (!removeOutliers) return points;
  const rejected = outlierMask(points.map(({ flux }) => flux));
  return points.filter((_, index) => !rejected[index]);
}
