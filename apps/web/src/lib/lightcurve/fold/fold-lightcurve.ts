/*! Centered folding adapted from Astropy 8.0.3 (BSD-3-Clause).
 * Copyright (c) 2011-2026, Astropy Developers. See LICENSE-ASTROPY.
 * TimeSeries.fold:
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/sampled.py
 * Inputs and original cadence identities are preserved; ties retain input order.
 */
import type { FluxInput, FoldedFlux } from "../light-curve-data";
import { elapsedFoldSeconds, foldSecondsPerDay, splitFoldDays } from "./fold-time-arithmetic";

export function foldLightCurve(
  input: FluxInput,
  period: number,
  epoch = input.time[0],
): FoldedFlux {
  if (!(period > 0) || !Number.isFinite(period) || !Number.isFinite(epoch))
    throw new Error("Folding requires a finite positive period and a finite epoch.");
  const periodSeconds = period * foldSecondsPerDay;
  if (!Number.isFinite(periodSeconds))
    throw new Error("Folding requires a finite positive period in seconds.");
  if (
    input.flux.length !== input.time.length ||
    input.sourceIndices.length !== input.time.length ||
    (input.fluxError !== undefined && input.fluxError.length !== input.time.length)
  )
    throw new Error("Light-curve columns must have aligned lengths.");
  if (input.time.some((time) => !Number.isFinite(time)))
    throw new Error("Light-curve times must be finite.");
  const halfPeriodSeconds = periodSeconds / 2;
  const epochParts = splitFoldDays(epoch);
  const phaseParts = Array.from(input.time, (time) => {
    // Match TimeSeries.fold's seconds arithmetic, including the addition of zero epoch phase.
    const shiftedSeconds = elapsedFoldSeconds(time, epochParts) + 0 + halfPeriodSeconds;
    let remainder = shiftedSeconds % periodSeconds;
    // NumPy remainder only adds the divisor to negative remainders. Adding it
    // unconditionally (then taking another remainder) loses positive low bits.
    if (remainder < 0) remainder += periodSeconds;
    const parts = splitFoldDays(remainder - halfPeriodSeconds, 0, foldSecondsPerDay);
    if (!Number.isFinite(parts[0] + parts[1]))
      throw new Error("Folding produced a nonfinite phase.");
    return parts;
  });
  const phase = Float64Array.from(phaseParts, ([day, fraction]) => day + fraction);
  // Distinct compensated times can collapse to the same displayed float64 phase.
  // Sort the retained parts, as Astropy does, before applying the stable tie rule.
  const order = Array.from({ length: phase.length }, (_, i) => i).sort(
    (a, b) => phaseParts[a][0] - phaseParts[b][0] || phaseParts[a][1] - phaseParts[b][1] || a - b,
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
