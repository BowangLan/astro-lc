/*! Simple Aperture Photometry types adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * TargetPixelFile aperture photometry and centroiding:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */

/** Pixel cube data needed by SAP; independent of FITS decoding and studio state. */
export interface SapPixelFrames {
  width: number;
  height: number;
  values: Float32Array | Float64Array;
  errors?: Float32Array | Float64Array | null;
  /** Maps time-ordered observations to rows in the stored pixel cube. */
  cadenceRows: Uint32Array;
  pipelineMask?: readonly boolean[] | null;
  /** Origin column coordinate of pixel (0, 0) on the detector (defaults to 0). */
  column?: number;
  /** Origin row coordinate of pixel (0, 0) on the detector (defaults to 0). */
  row?: number;
}

export interface SapInput {
  time: Float64Array;
  pixelFrames: SapPixelFrames | null;
}

export type SapMask =
  | "default"
  | "pipeline"
  | "threshold"
  | "all"
  | "background"
  | "empty"
  | readonly number[]
  | readonly boolean[];

export type SapFluxMethod = "sum" | "median" | "mean";

export type SapCentroidMethod = "moments" | "quadratic";

/**
 * Options corresponding to upstream TargetPixelFile.extract_aperture_photometry()
 * and TargetPixelFile.create_threshold_mask().
 * @see https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */
export interface SapOptions {
  aperture_mask?: SapMask | null;
  flux_method?: SapFluxMethod;
  centroid_method?: SapCentroidMethod;
  threshold?: number;
  reference_pixel?: "center" | readonly [number, number] | null;
}

export interface SapDiagnostics {
  method: "sap";
  reference: string;
  resolvedMaskKind: string;
  aperturePixels: number[];
  fluxMethod: SapFluxMethod;
  centroidMethod: SapCentroidMethod;
  warnings: string[];
}

export interface SapCentroids {
  centroidCol: Float64Array;
  centroidRow: Float64Array;
}

export interface ResolvedSapApertureMask {
  resolvedMaskKind: string;
  mask: boolean[];
  aperturePixels: number[];
}

export interface ThresholdMaskStats {
  indices: number[];
  mask: boolean[];
  median: number;
  mad: number;
  sigmaScale: number;
  cutoff: number;
}

export interface SapResult {
  flux: Float64Array;
  fluxError: Float64Array;
  centroidCol: Float64Array;
  centroidRow: Float64Array;
  diagnostics: SapDiagnostics;
}
