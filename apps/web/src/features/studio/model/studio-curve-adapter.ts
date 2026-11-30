import type {
  LightCurveData,
  LightCurveTimeMetadata,
} from "../../../lib/lightcurve/light-curve-data";
import type { FitsObservation } from "./fits";

/** Stored FITS units/reference are passed explicitly; an unknown time scale stays unknown. */
export function observationTimeMetadata(observation: FitsObservation): LightCurveTimeMetadata {
  return {
    unit: observation.timeUnit ?? null,
    referenceBjd: observation.metadata?.bjdRef ?? null,
  };
}

/**
 * Presentation-only alignment. Engine sourceIndices refer to observation.time,
 * never to raw FITS rows (pixelFrames.cadenceRows serves that separate purpose).
 * A shorter/reordered scientific curve remains intact; omitted chart samples
 * become NaN. Binned/resampled results need a different presentation adapter.
 */
export function validateObservationCadences(curve: LightCurveData, time: Float64Array): void {
  const n = curve.time.length;
  if (
    curve.flux.length !== n ||
    curve.sourceIndices.length !== n ||
    (curve.fluxError && curve.fluxError.length !== n)
  ) {
    throw new Error("Computed light curve columns must have matching lengths.");
  }
  const seen = new Set<number>();
  for (let row = 0; row < n; row++) {
    const index = curve.sourceIndices[row];
    if (index >= time.length || seen.has(index)) {
      throw new Error("Computed light curve has an invalid or repeated source cadence index.");
    }
    if (curve.time[row] !== time[index]) {
      throw new Error("Computed light curve timestamps do not match their source cadence indices.");
    }
    seen.add(index);
  }
}

export function alignCurveToObservation(curve: LightCurveData, time: Float64Array) {
  validateObservationCadences(curve, time);
  const flux = new Float64Array(time.length).fill(NaN);
  const fluxError = curve.fluxError ? new Float64Array(time.length).fill(NaN) : undefined;
  for (let row = 0; row < curve.time.length; row++) {
    const index = curve.sourceIndices[row];
    flux[index] = curve.flux[row];
    if (fluxError && curve.fluxError) fluxError[index] = curve.fluxError[row];
  }
  return { flux, fluxError };
}
