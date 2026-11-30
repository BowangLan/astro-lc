import type { FluxInput } from "../../lightcurve/light-curve-data";

/** Validate source measurements before preprocessing can alter their values. */
export function validatePeriodSearchInput(input: FluxInput): void {
  if (input.time.length < 5)
    throw new Error("Period search needs at least five usable observations.");
  if (
    input.flux.length !== input.time.length ||
    input.sourceIndices.length !== input.time.length ||
    (input.fluxError && input.fluxError.length !== input.time.length)
  )
    throw new Error("Flux input columns must have matching lengths.");
  for (let i = 0; i < input.time.length; i++) {
    if (!Number.isFinite(input.time[i]) || !Number.isFinite(input.flux[i]))
      throw new Error("Period search requires finite time and flux values.");
    if (i && input.time[i] < input.time[i - 1])
      throw new Error("Period search requires timestamps sorted in ascending order.");
  }
  // A polynomial projection can introduce a few ulps of artificial variation.
  // Reject constant source measurements before flattening creates such noise.
  if (input.flux.every((value) => value === input.flux[0]))
    throw new Error("This flux layer is constant; there is no periodic signal to search.");
}
