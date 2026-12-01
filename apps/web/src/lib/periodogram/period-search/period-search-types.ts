import type { FluxInput } from "../../lightcurve/light-curve-data";

export type PeriodogramMethod = "bls" | "lomb-scargle";

export interface PeriodSearchOptions {
  method: PeriodogramMethod;
  flatten: boolean;
  windowLength: number;
  excludeTimeRanges?: readonly (readonly [number, number])[];
  outlierSigma?: number;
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
