/*! Centered folding adapted from Astropy 8.0.3 (BSD-3-Clause).
 * Copyright (c) 2011-2026, Astropy Developers. See LICENSE-ASTROPY.
 * TimeSeries.fold:
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/sampled.py
 * Inputs and original cadence identities are preserved; ties retain input order.
 */
import type { FluxInput, FoldedFlux } from "../light-curve-data";
import {
  elapsedFoldSeconds,
  foldSecondsPerDay,
  foldSecondsToDays,
  splitFoldDays,
} from "./fold-time-arithmetic";

export function foldLightCurve(
  input: FluxInput,
  period: number,
  epoch = input.time[0],
): FoldedFlux {
  if (!(period > 0) || !Number.isFinite(period) || !Number.isFinite(epoch))
    throw new Error("Folding requires a finite positive period and a finite epoch.");
  const periodSeconds = period * foldSecondsPerDay;
  const halfPeriodSeconds = periodSeconds / 2;
  const epochParts = splitFoldDays(epoch);
  const phase = Float64Array.from(input.time, (time) => {
    // Match TimeSeries.fold's seconds arithmetic, including the addition of zero epoch phase.
    const shiftedSeconds = elapsedFoldSeconds(time, epochParts) + 0 + halfPeriodSeconds;
    let remainder = shiftedSeconds % periodSeconds;
    // NumPy remainder only adds the divisor to negative remainders. Adding it
    // unconditionally (then taking another remainder) loses positive low bits.
    if (remainder < 0) remainder += periodSeconds;
    return foldSecondsToDays(remainder - halfPeriodSeconds);
  });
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
