/*! Data contracts for the Cotrending Basis Vectors (CBV) corrector, adapted from Lightkurve.
 * Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * CBVCorrector & CotrendingBasisVectors:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
 * Goodness metrics:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/metrics.py
 * RegressionCorrector:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 */

/** Named CBV basis types supported by Kepler, K2, and TESS. */
export type CbvTypeName = "SingleScale" | "MultiScale1" | "MultiScale2" | "MultiScale3" | "Spike";

/** A single set of Cotrending Basis Vectors (corresponding to one CotrendingBasisVectors table). */
export interface CbvSet {
  cbvType: "SingleScale" | "MultiScale" | "Spike";
  /** Multi-scale band number (1, 2, 3, ...), required when cbvType is "MultiScale". */
  band?: number | null;
  time: Float64Array;
  cadenceno: Int32Array | Float64Array;
  gapIndicators?: readonly boolean[];
  /** Map from 1-based vector index (1, 2, ...) to basis vector values at each CBV cadence. */
  vectors: Record<number, Float64Array>;
}

/** 1-based CBV vector index selector or "ALL" to include every available vector in a set. */
export type CbvIndicesSpec = "ALL" | readonly number[];

/** Solver backend corresponding to CBVCorrector.correct(), correct_gaussian_prior(), and correct_elasticnet(). */
export type CbvSolverMode = "correct" | "gaussian_prior" | "elasticnet";

/** Minimal library-owned light curve and CBV input contract, independent of FITS/UI state. */
export interface CbvInput {
  time: Float64Array;
  flux: Float64Array;
  fluxError?: Float64Array | null;
  cadenceno?: Int32Array | Float64Array | null;
  /** Flux unit string; when provided, must be compatible with electrons per second (e-/s). */
  unit?: string | null;
  mission?: string | null;
  cbvs: readonly CbvSet[];
  /** Optional neighboring target flux arrays (aligned to input.time) for the under-fitting metric. */
  neighborFluxes?: readonly Float64Array[] | null;
}

/**
 * Options corresponding to upstream CBVCorrector.__init__(), correct(),
 * correct_gaussian_prior(), and correct_elasticnet().
 * @see https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
 */
export interface CbvOptions {
  solver?: CbvSolverMode;
  interpolate_cbvs?: boolean;
  extrapolate_cbvs?: boolean;
  cbv_type?: readonly CbvTypeName[] | null;
  cbv_indices?: readonly CbvIndicesSpec[] | null;
  /** Optional extra design matrix in row-major shape (nCadences x nRegressors). */
  ext_dm?: readonly (readonly number[])[] | null;
  cadence_mask?: ArrayLike<boolean | number> | null;
  alpha_bounds?: readonly [number, number];
  target_over_score?: number;
  target_under_score?: number;
  max_iter?: number;
  alpha?: number;
  l1_ratio?: number;
  tol?: number;
  sigma?: number;
  niters?: number;
  propagate_errors?: boolean;
  /** Optional reproducibility seed for stochastic WGN over-fit evaluation and error propagation. */
  random_seed?: number;
}

export interface CbvDiagnostics {
  method: "cbv";
  solver: CbvSolverMode;
  reference: string;
  alpha: number;
  overFittingScore: number | null;
  underFittingScore: number | null;
  cbvTypesUsed: string[];
  vectorCount: number;
  interpolated: boolean;
  extrapolated: boolean;
  retainedCadenceIndices: number[];
  fitCadences: number;
  excludedCadences: number;
  model: Float64Array;
  fitMask: boolean[];
  coefficients: Float64Array;
  warnings: string[];
}

export interface CbvResult {
  flux: Float64Array;
  fluxError: Float64Array;
  diagnostics: CbvDiagnostics;
}
