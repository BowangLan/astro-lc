/*! Types for the Self Flat-Fielding (SFF) corrector port of Lightkurve.
 * Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Source pinned to the port's reference revision:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
 */

/** Minimal light-curve and centroid data needed by SFF; independent of FITS and UI state. */
export interface SffInput {
  time: Float64Array;
  /** Preserve the source scalar dtype: Lightkurve normalizes in that dtype. */
  flux: Float32Array | Float64Array;
  fluxError?: Float32Array | Float64Array | null;
  centroidCol: Float64Array;
  centroidRow: Float64Array;
  unit?: string | null;
  mission?: string | null;
}

/**
 * Numerical options corresponding to upstream SFFCorrector.correct() and RegressionCorrector.correct().
 * @see https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
 */
export interface SffOptions {
  centroid_col?: Float64Array | readonly number[] | null;
  centroid_row?: Float64Array | readonly number[] | null;
  windows?: number;
  bins?: number;
  timescale?: number;
  breakindex?: number | readonly number[] | null;
  degree?: number;
  restore_trend?: boolean;
  sparse?: boolean;
  cadence_mask?: ArrayLike<boolean | number> | null;
  sigma?: number;
  niters?: number;
  propagate_errors?: boolean;
  /** Additional regressor columns (rows x cols), aligned to input or retained cadences. */
  additional_design_matrix?: readonly (readonly number[])[] | null;
  /** Optional reproducibility seed for the reference's stochastic 100-draw uncertainty estimate. */
  random_seed?: number;
}

export interface SffDiagnostics {
  method: "sff";
  reference: string;
  windows: number;
  bins: number;
  timescale: number;
  degree: number;
  windowPoints: number[];
  arclength: Float64Array;
  retainedCadenceIndices: number[];
  fitCadences: number;
  excludedCadences: number;
  iterations: number;
  model: Float64Array;
  splineModel: Float64Array;
  sffModel: Float64Array;
  fitMask: boolean[];
  warnings: string[];
}

export interface SffResult {
  flux: Float64Array;
  fluxError: Float64Array;
  diagnostics: SffDiagnostics;
}
