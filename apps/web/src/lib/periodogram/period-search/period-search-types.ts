export type PeriodogramMethod = "bls" | "lomb-scargle";

/** All time values and durations use days; columns have matching lengths. */
export interface FluxInput {
  time: Float64Array;
  flux: Float64Array;
  fluxError?: Float64Array;
  sourceIndices: Uint32Array;
}

export interface PeriodSearchOptions {
  method: PeriodogramMethod;
  flatten: boolean;
  windowLength: number;
  minimumPeriod?: number;
  maximumPeriod?: number;
  frequencyFactor: number;
  durations: readonly number[];
}

export interface PeriodSearchResult {
  curve: FluxInput;
  period: Float64Array;
  power: Float64Array;
  transitTime: Float64Array;
  duration: Float64Array;
  bestIndex: number;
  weighting: "weighted" | "unweighted";
  warnings: string[];
}

export interface FoldedFlux extends FluxInput {
  originalTime: Float64Array;
  period: number;
  epoch: number;
}
