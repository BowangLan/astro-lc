import type { FluxInput } from "../light-curve-data";
import { outlierMask } from "../outliers/remove-outliers";

/** Applied after detrending: inclusive time exclusions, then iterative sigma clipping. */
export function selectLightCurve(
  input: FluxInput,
  excludeTimeRanges: readonly (readonly [number, number])[] = [],
  outlierSigma?: number,
): FluxInput {
  for (const [start, end] of excludeTimeRanges) {
    if (!Number.isFinite(start + end) || end < start)
      throw new Error("Excluded time ranges need finite, ordered bounds.");
  }
  if (!excludeTimeRanges.length && outlierSigma === undefined) return input;
  let rows = Array.from(input.time, (_, i) => i).filter(
    (i) =>
      !excludeTimeRanges.some(([start, end]) => input.time[i] >= start && input.time[i] <= end),
  );
  if (outlierSigma !== undefined) {
    const rejected = outlierMask(
      rows.map((i) => input.flux[i]),
      outlierSigma,
    );
    rows = rows.filter((_, i) => !rejected[i]);
  }
  return {
    ...input,
    time: Float64Array.from(rows, (i) => input.time[i]),
    flux: Float64Array.from(rows, (i) => input.flux[i]),
    fluxError: input.fluxError ? Float64Array.from(rows, (i) => input.fluxError![i]) : undefined,
    sourceIndices: Uint32Array.from(rows, (i) => input.sourceIndices[i]),
  };
}
