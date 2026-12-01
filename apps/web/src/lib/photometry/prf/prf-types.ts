/*! Kepler PRF photometry types adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * KeplerPRF:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/prfmodel.py
 * TPFModel & PRFPhotometry:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/tpfmodel.py
 * KeplerTargetPixelFile PRF methods:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */

/** Single supersampled PRF extension from a Kepler PRF calibration FITS file (HDU 1..5). */
export interface PrfCalibrationHdu {
  width: number;
  height: number;
  data: Float32Array | Float64Array;
  crval1p: number;
  crval2p: number;
  cdelt1p: number;
  cdelt2p: number;
}

/** Calibration images and metadata for a Kepler CCD channel's PRF model. */
export interface PrfCalibrationData {
  channel: number;
  module: number;
  output: number;
  hdus: readonly PrfCalibrationHdu[];
}

/** Parameter prior specification corresponding to oktopus GaussianPrior, UniformPrior, and FixedValuePrior. */
export type PrfPriorSpec =
  | { kind: "gaussian"; mean: number; variance: number }
  | { kind: "uniform"; lower: number; upper: number }
  | { kind: "fixed"; value: number };

/** Prior beliefs about a single star's detector position and flux. */
export interface PrfStarPrior {
  col: PrfPriorSpec;
  row: PrfPriorSpec;
  flux: PrfPriorSpec;
  targetId?: string | number | null;
}

/** Prior belief about the uniform per-pixel background flux. */
export interface PrfBackgroundPrior {
  flux: PrfPriorSpec;
}

/** Prior beliefs about the telescope focus (pixel scale stretch and rotation). */
export interface PrfFocusPrior {
  scale_col: PrfPriorSpec;
  scale_row: PrfPriorSpec;
  rotation_angle: PrfPriorSpec;
}

/** Prior beliefs about the telescope pointing motion per cadence. */
export interface PrfMotionPrior {
  shift_col: PrfPriorSpec;
  shift_row: PrfPriorSpec;
}

export type PrfLossFunction = "poisson" | "gaussian";

export type PrfOptimizerMethod = "powell" | "nelder-mead";

/** Pixel cube data needed by PRF photometry; independent of FITS decoding and UI state. */
export interface PrfPixelFrames {
  width: number;
  height: number;
  values: Float32Array | Float64Array;
  background?: Float32Array | Float64Array | null;
  errors?: Float32Array | Float64Array | null;
  /** Maps time-ordered observations to rows in the stored pixel cube. */
  cadenceRows: Uint32Array;
  pipelineMask?: readonly boolean[] | null;
  /** Detector column coordinate of the lower-left pixel (CRVAL1P / 1CRV4P). */
  column: number;
  /** Detector row coordinate of the lower-left pixel (CRVAL2P / 2CRV4P). */
  row: number;
}

/** Input observation contract for Kepler/K2 PRF photometry. */
export interface PrfInput {
  mission?: string | null;
  channel?: number | null;
  targetId?: string | number | null;
  time: Float64Array;
  pixelFrames: PrfPixelFrames | null;
  posCorr1?: Float64Array | null;
  posCorr2?: Float64Array | null;
  calibration: PrfCalibrationData | null;
}

/**
 * Numerical options corresponding to upstream KeplerTargetPixelFile.extract_prf_photometry(),
 * get_model(), TPFModel, and TPFModel.fit().
 */
export interface PrfOptions {
  cadences?: readonly number[] | null;
  star_priors?: readonly PrfStarPrior[] | null;
  background_prior?: PrfBackgroundPrior | null;
  focus_prior?: PrfFocusPrior | null;
  motion_prior?: PrfMotionPrior | null;
  fit_background?: boolean;
  fit_focus?: boolean;
  fit_motion?: boolean;
  loss_function?: PrfLossFunction;
  optimizer_method?: PrfOptimizerMethod;
  max_iter?: number;
  tol?: number;
  star_index?: number;
  /** Opt in to cadence-to-cadence warm starts; upstream initializes every fit from priors. */
  warm_start?: boolean;
}

/** Fitted parameters for a single star in a cadence. */
export interface PrfStarParameters {
  col: number;
  row: number;
  flux: number;
  targetId?: string | number | null;
}

/** Fitted background parameters for a cadence. */
export interface PrfBackgroundParameters {
  flux: number;
  fitted: boolean;
}

/** Fitted focus parameters for a cadence. */
export interface PrfFocusParameters {
  scale_col: number;
  scale_row: number;
  rotation_angle: number;
  fitted: boolean;
}

/** Fitted pointing motion parameters for a cadence. */
export interface PrfMotionParameters {
  shift_col: number;
  shift_row: number;
  fitted: boolean;
}

/** Combined parameter state of a TPFModel for a single cadence. */
export interface TpfModelParameters {
  stars: PrfStarParameters[];
  background: PrfBackgroundParameters;
  focus: PrfFocusParameters;
  motion: PrfMotionParameters;
}

/** Result of fitting a TPFModel to a single cadence image. */
export interface TpfFitResult {
  parameters: TpfModelParameters;
  predictedImage: Float64Array;
  residualImage: Float64Array;
  lossValue: number;
  iterations: number;
  evaluations: number;
  converged: boolean;
}

/** Diagnostic metadata returned alongside the extracted PRF light curve. */
export interface PrfDiagnostics {
  method: "prf";
  reference: string;
  channel: number;
  module: number;
  output: number;
  fittedCadences: number;
  totalCadences: number;
  starCount: number;
  fitBackground: boolean;
  fitFocus: boolean;
  fitMotion: boolean;
  backgroundFlux: Float64Array;
  starCol: Float64Array;
  starRow: Float64Array;
  lossValues: Float64Array;
  warnings: string[];
}

/** Extracted PRF light curve and diagnostics. */
export interface PrfResult {
  flux: Float64Array;
  fluxError: Float64Array;
  diagnostics: PrfDiagnostics;
}
