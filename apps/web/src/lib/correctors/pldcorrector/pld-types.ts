/** Pixel data needed by PLD; independent of FITS decoding and studio state. */
export interface PldPixelFrames {
  width: number;
  height: number;
  values: Float32Array | Float64Array;
  errors?: Float32Array | Float64Array | null;
  /** Maps time-ordered observations to rows in the stored pixel cube. */
  cadenceRows: Uint32Array;
  pipelineMask?: readonly boolean[] | null;
}

export interface PldInput {
  mission?: string | null;
  time: Float64Array;
  pixelFrames: PldPixelFrames | null;
}

export type PldMask =
  | "all"
  | "pipeline"
  | "threshold"
  | "background"
  | "empty"
  | readonly number[]
  | readonly boolean[];
/**
 * Numerical options corresponding to upstream PLDCorrector.correct().
 * @see https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/pldcorrector.py
 */
export interface PldOptions {
  pld_order?: number | null;
  pca_components?: number | null;
  pld_aperture_mask?: PldMask | null;
  background_aperture_mask?: PldMask | null;
  spline_n_knots?: number | null;
  spline_degree?: number;
  normalize_background_pixels?: boolean | null;
  restore_trend?: boolean;
  sparse?: boolean;
  cadence_mask?: ArrayLike<boolean | number>;
  sigma?: number;
  niters?: number;
  propagate_errors?: boolean;
  /** Reproducibility seed for randomized PCA and the stochastic uncertainty estimate. */
  random_seed?: number;
  /** Optional numerical-stage instrumentation; vectors remain owned by the corrector. */
  pca_trace?: (stage: string, vectors: readonly Float64Array[]) => void;
}

export interface PldDiagnostics {
  method: "pld";
  reference: string;
  weighting: "weighted";
  order: number;
  components: number;
  fitCadences: number;
  excludedCadences: number;
  qualityPolicy: "input-cadences";
  iterations: number;
  warnings: string[];
  aperturePixels: number[];
  pldPixels: number[];
  backgroundPixels: number[];
  retainedCadenceIndices: number[];
  model: Float64Array;
  modelError: Float64Array;
  pixelModel: Float64Array;
  backgroundModel: Float64Array;
  splineModel: Float64Array;
  fitMask: boolean[];
}

export interface PldResult {
  flux: Float64Array;
  fluxError: Float64Array;
  diagnostics: PldDiagnostics;
}
