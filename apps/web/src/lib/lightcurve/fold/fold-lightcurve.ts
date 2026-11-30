/** Independent centered phase wrapping; inputs and original cadence identities are preserved. */
import type { FluxInput, FoldedFlux } from "../../periodogram/period-search/period-search-types";
import { modulo } from "../../periodogram/period-search/period-search-numerics";

export function foldLightCurve(
  input: FluxInput,
  period: number,
  epoch = input.time[0],
): FoldedFlux {
  if (!(period > 0) || !Number.isFinite(period) || !Number.isFinite(epoch))
    throw new Error("Folding requires a finite positive period and a finite epoch.");
  const phase = Float64Array.from(
    input.time,
    (time) => modulo(time - epoch + period / 2, period) - period / 2,
  );
  const order = Array.from({ length: phase.length }, (_, i) => i).sort(
    (a, b) => phase[a] - phase[b] || a - b,
  );
  return {
    time: Float64Array.from(order, (i) => phase[i]),
    originalTime: Float64Array.from(order, (i) => input.time[i]),
    flux: Float64Array.from(order, (i) => input.flux[i]),
    fluxError: input.fluxError ? Float64Array.from(order, (i) => input.fluxError![i]) : undefined,
    sourceIndices: Uint32Array.from(order, (i) => input.sourceIndices[i]),
    period,
    epoch,
  };
}
