/** Scientific time metadata. Unknown format/scale stay unspecified rather than inferred. */
export interface LightCurveTimeMetadata {
  unit: string | null;
  format?: string | null;
  scale?: string | null;
  referenceBjd?: number | null;
}

/**
 * A scientific curve with explicit cadence identity, independent of FITS and UI state.
 * sourceIndices[i] identifies the source observation cadence for row i; it is not a FITS row.
 * Values retain their scalar precision. A resampling operation must define a different
 * lineage contract rather than inventing a one-to-one sourceIndices mapping.
 */
export interface LightCurveData {
  time: Float64Array;
  flux: Float32Array | Float64Array;
  fluxError?: Float32Array | Float64Array;
  sourceIndices: Uint32Array;
  timeMetadata?: LightCurveTimeMetadata;
  fluxUnit?: string | null;
}

/** Numerical input used by the existing flatten/fold/period implementations; time is in days. */
export interface FluxInput extends LightCurveData {
  flux: Float64Array;
  fluxError?: Float64Array;
}

export interface FoldedFlux extends FluxInput {
  originalTime: Float64Array;
  period: number;
  epoch: number;
}
