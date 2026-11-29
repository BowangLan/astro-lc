/*! Simple Aperture Photometry adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * TargetPixelFile aperture masks, threshold masks, and aperture photometry:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */
import { estimateCentroids } from "./sap-centroids";
import { sourceRound } from "./sap-numerics";
import type { SourceRound } from "./sap-numerics";
import type {
  ResolvedSapApertureMask,
  SapCentroidMethod,
  SapFluxMethod,
  SapInput,
  SapMask,
  SapOptions,
  SapPixelFrames,
  SapResult,
  ThresholdMaskStats,
} from "./sap-types";

const reference =
  "lightkurve/TargetPixelFile.extract_aperture_photometry@f762d52b09f0e928b691e4a5700dcb849fcbcb27";

function nanMedian(
  values: ArrayLike<number>,
  length = values.length,
  round: SourceRound = (value) => value,
): number {
  const nonNaN: number[] = [];
  for (let i = 0; i < length; i++) {
    const value = values[i];
    if (!Number.isNaN(value)) nonNaN.push(value);
  }
  if (nonNaN.length === 0) return NaN;
  nonNaN.sort((a, b) => a - b);
  const mid = Math.floor(nonNaN.length / 2);
  return nonNaN.length % 2 === 1 ? nonNaN[mid] : round(round(nonNaN[mid - 1] + nonNaN[mid]) / 2);
}

function validateFrameGeometry(frames: SapPixelFrames, cadenceRows: Uint32Array): number {
  const { width, height, values, errors } = frames;
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error("Pixel frame dimensions must be positive integers.");
  }
  const frameSize = width * height;
  for (let i = 0; i < cadenceRows.length; i++) {
    const end = (cadenceRows[i] + 1) * frameSize;
    if (end > values.length) {
      throw new RangeError("Cadence row index exceeds pixel cube length.");
    }
    if (errors != null && end > errors.length) {
      throw new RangeError("Cadence row index exceeds pixel error cube length.");
    }
  }
  return frameSize;
}

/**
 * Computes the per-pixel median image across `cadenceRows`, ignoring NaN values.
 * Mirrors `np.nanmedian(self.flux, axis=0)` in `TargetPixelFile.create_threshold_mask`.
 */
export function computeMedianImage(
  frames: SapPixelFrames,
  cadenceRows: Uint32Array = frames.cadenceRows,
): Float64Array {
  const frameSize = validateFrameGeometry(frames, cadenceRows);
  const { values } = frames;
  const count = cadenceRows.length;
  const column = new Float64Array(count);
  const image = new Float64Array(frameSize);

  for (let pixel = 0; pixel < frameSize; pixel++) {
    for (let i = 0; i < count; i++) {
      column[i] = values[cadenceRows[i] * frameSize + pixel];
    }
    image[pixel] = nanMedian(column, count, sourceRound(values));
  }

  return image;
}

/**
 * Evaluates a boolean threshold mask selecting pixels whose median flux exceeds
 * `median + 1.4826 * MAD * threshold`, returning both the mask and robust
 * threshold statistics. When `referencePixel` is non-null, only the 4-connected
 * region closest to `[col, row]` (or frame center) is retained.
 * Mirrors `TargetPixelFile.create_threshold_mask`.
 */
export function evaluateThresholdMask(
  medianImage: Float64Array,
  width: number,
  height: number,
  threshold = 3,
  referencePixel: "center" | readonly [number, number] | null = "center",
  float32 = false,
): ThresholdMaskStats {
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error("Pixel frame dimensions must be positive integers.");
  }
  const size = width * height;
  if (medianImage.length !== size) {
    throw new Error(
      `Median image length ${medianImage.length} does not match dimensions ${width}x${height}.`,
    );
  }
  if (!Number.isFinite(threshold)) {
    throw new Error("Threshold must be a finite number.");
  }

  const finiteVals: number[] = [];
  for (let i = 0; i < size; i++) {
    const value = medianImage[i];
    if (Number.isFinite(value)) finiteVals.push(value);
  }

  const round = float32 ? Math.fround : (value: number) => value;
  const finiteMedian = nanMedian(finiteVals, finiteVals.length, round);
  const absDeviations = finiteVals.map((value) => Math.abs(round(value - finiteMedian)));
  const mad = nanMedian(absDeviations, absDeviations.length, round);
  const overallMedian = nanMedian(medianImage, medianImage.length, round);
  const sigmaScale = round(1.4826 * mad);
  const madCut = round(round(sigmaScale * threshold) + overallMedian);

  const selected = new Array<boolean>(size);
  let anySelected = false;
  for (let i = 0; i < size; i++) {
    const value = medianImage[i];
    const normalized = Number.isNaN(value) ? 0 : value;
    const on = normalized >= madCut;
    selected[i] = on;
    if (on) anySelected = true;
  }

  let mask = selected;
  if (referencePixel !== null && anySelected) {
    let refCol: number;
    let refRow: number;
    if (referencePixel === "center") {
      refCol = width / 2;
      refRow = height / 2;
    } else {
      refCol = referencePixel[0];
      refRow = referencePixel[1];
      if (!Number.isFinite(refCol) || !Number.isFinite(refRow)) {
        throw new Error("reference_pixel coordinates must be finite numbers.");
      }
    }

    let closest = -1;
    let minDistance = Infinity;
    for (let i = 0; i < size; i++) {
      if (!selected[i]) continue;
      const col = i % width;
      const row = Math.floor(i / width);
      const distance = Math.hypot(row - refRow, col - refCol);
      if (distance < minDistance) {
        minDistance = distance;
        closest = i;
      }
    }

    if (closest !== -1) {
      const component = new Array<boolean>(size).fill(false);
      component[closest] = true;
      const queue = [closest];
      for (let cursor = 0; cursor < queue.length; cursor++) {
        const index = queue[cursor];
        const col = index % width;
        const row = Math.floor(index / width);
        if (col > 0 && selected[index - 1] && !component[index - 1]) {
          component[index - 1] = true;
          queue.push(index - 1);
        }
        if (col + 1 < width && selected[index + 1] && !component[index + 1]) {
          component[index + 1] = true;
          queue.push(index + 1);
        }
        if (row > 0 && selected[index - width] && !component[index - width]) {
          component[index - width] = true;
          queue.push(index - width);
        }
        if (row + 1 < height && selected[index + width] && !component[index + width]) {
          component[index + width] = true;
          queue.push(index + width);
        }
      }
      mask = component;
    }
  }

  const indices: number[] = [];
  for (let i = 0; i < size; i++) {
    if (mask[i]) indices.push(i);
  }

  return {
    indices,
    mask,
    median: overallMedian,
    mad,
    sigmaScale,
    cutoff: madCut,
  };
}

/**
 * Creates a boolean threshold mask selecting pixels whose median flux exceeds
 * `median + 1.4826 * MAD * threshold`. When `referencePixel` is non-null, only
 * the 4-connected region closest to `[col, row]` (or frame center) is retained.
 * Mirrors `TargetPixelFile.create_threshold_mask`.
 */
export function createThresholdMask(
  medianImage: Float64Array,
  width: number,
  height: number,
  threshold = 3,
  referencePixel: "center" | readonly [number, number] | null = "center",
  float32 = false,
): boolean[] {
  return evaluateThresholdMask(medianImage, width, height, threshold, referencePixel, float32).mask;
}

function getEffectivePipelineMask(frames: SapPixelFrames, size: number): boolean[] {
  if (frames.pipelineMask == null) {
    // Mirrors TargetPixelFile.pipeline_mask: when the APERTURE HDU is missing,
    // all pixels are selected.
    return new Array<boolean>(size).fill(true);
  }
  if (frames.pipelineMask.length !== size) {
    throw new Error(
      `pipelineMask length ${frames.pipelineMask.length} does not match frame size ${size}.`,
    );
  }
  return Array.from(frames.pipelineMask, Boolean);
}

/**
 * Resolves `apertureMask` into a concrete boolean mask and sorted pixel index list.
 * Mirrors `TargetPixelFile._resolve_default_aperture_mask` and `_parse_aperture_mask`.
 */
export function resolveSapApertureMask(
  frames: SapPixelFrames,
  apertureMask: SapMask | null = "default",
  options: {
    threshold?: number;
    reference_pixel?: "center" | readonly [number, number] | null;
    medianImage?: Float64Array;
  } = {},
): ResolvedSapApertureMask {
  const frameSize = validateFrameGeometry(frames, frames.cadenceRows);
  const { width, height } = frames;

  let resolvedInput: SapMask | null = apertureMask;
  let resolvedMaskKind: string;
  let mask: boolean[];

  if (typeof resolvedInput === "string" && resolvedInput.toLowerCase() === "default") {
    const pipelineMask = getEffectivePipelineMask(frames, frameSize);
    resolvedInput = pipelineMask.some(Boolean) ? "pipeline" : "threshold";
  }

  if (resolvedInput === null) {
    resolvedMaskKind = "all";
    mask = new Array<boolean>(frameSize).fill(true);
  } else if (typeof resolvedInput === "string") {
    const kind = resolvedInput.toLowerCase();
    if (kind === "all") {
      resolvedMaskKind = "all";
      mask = new Array<boolean>(frameSize).fill(true);
    } else if (kind === "pipeline") {
      const pipelineMask = getEffectivePipelineMask(frames, frameSize);
      if (!pipelineMask.some(Boolean)) {
        throw new Error(
          "_parse_aperture_mask: 'pipeline' is requested, but it is missing or empty.",
        );
      }
      resolvedMaskKind = "pipeline";
      mask = pipelineMask;
    } else if (kind === "threshold") {
      const medianImage = options.medianImage ?? computeMedianImage(frames);
      resolvedMaskKind = "threshold";
      mask = createThresholdMask(
        medianImage,
        width,
        height,
        options.threshold ?? 3,
        options.reference_pixel === undefined ? "center" : options.reference_pixel,
        frames.values instanceof Float32Array,
      );
    } else if (kind === "background") {
      const medianImage = options.medianImage ?? computeMedianImage(frames);
      const sourceMask = createThresholdMask(
        medianImage,
        width,
        height,
        0,
        null,
        frames.values instanceof Float32Array,
      );
      resolvedMaskKind = "background";
      mask = sourceMask.map((on) => !on);
    } else if (kind === "empty") {
      resolvedMaskKind = "empty";
      mask = new Array<boolean>(frameSize).fill(false);
    } else {
      throw new Error(`Unsupported SAP aperture mask: '${resolvedInput}'.`);
    }
  } else if (Array.isArray(resolvedInput)) {
    resolvedMaskKind = "custom";
    if (resolvedInput.length > 0 && typeof resolvedInput[0] === "boolean") {
      if (resolvedInput.length !== frameSize) {
        throw new Error(
          `\`aperture_mask\` has length ${resolvedInput.length}, but the flux data has size ${frameSize}.`,
        );
      }
      mask = (resolvedInput as readonly boolean[]).map(Boolean);
    } else {
      mask = new Array<boolean>(frameSize).fill(false);
      for (const pixel of resolvedInput as readonly number[]) {
        if (!Number.isInteger(pixel) || pixel < 0 || pixel >= frameSize) {
          throw new RangeError("Aperture contains an invalid pixel index.");
        }
        mask[pixel] = true;
      }
    }
  } else {
    throw new Error("Unsupported SAP aperture mask.");
  }

  const aperturePixels: number[] = [];
  for (let i = 0; i < frameSize; i++) {
    if (mask[i]) aperturePixels.push(i);
  }

  return { resolvedMaskKind, mask, aperturePixels };
}

/**
 * Extracts a Simple Aperture Photometry light curve and centroid time series.
 * Mirrors `TargetPixelFile.extract_aperture_photometry` and `_aperture_photometry`.
 * Does not mutate input arrays.
 */
export function extractSapLightCurve(input: SapInput, options: SapOptions = {}): SapResult {
  const frames = input.pixelFrames;
  if (!frames) {
    throw new Error("SAP requires a target pixel file.");
  }
  const n = input.time.length;
  if (frames.cadenceRows.length !== n) {
    throw new Error("Pixel rows and observation times are not aligned.");
  }
  const frameSize = validateFrameGeometry(frames, frames.cadenceRows);

  const fluxMethod: SapFluxMethod = options.flux_method ?? "sum";
  if (fluxMethod !== "sum" && fluxMethod !== "median" && fluxMethod !== "mean") {
    throw new Error("`flux_method` must be one of 'sum', 'median', or 'mean'.");
  }
  const centroidMethod: SapCentroidMethod = options.centroid_method ?? "moments";
  if (centroidMethod !== "moments" && centroidMethod !== "quadratic") {
    throw new Error("`centroid_method` must be one of 'moments' or 'quadratic'.");
  }

  const { resolvedMaskKind, mask, aperturePixels } = resolveSapApertureMask(
    frames,
    options.aperture_mask === undefined ? "default" : options.aperture_mask,
    {
      threshold: options.threshold,
      reference_pixel: options.reference_pixel,
    },
  );

  const warnings: string[] = [];
  if (aperturePixels.length === 0) {
    warnings.push("Warning: aperture mask contains zero pixels.");
  }

  const { centroidCol, centroidRow } = estimateCentroids(frames, mask, centroidMethod);

  const flux = new Float64Array(n);
  const fluxError = new Float64Array(n);
  const { values, errors, cadenceRows } = frames;
  const roundFlux = sourceRound(values);
  const roundError = errors == null ? (value: number) => value : sourceRound(errors);
  const apLen = aperturePixels.length;
  const fluxScratch = fluxMethod === "median" ? new Float64Array(apLen) : null;
  const errorSqScratch = fluxMethod === "median" && errors != null ? new Float64Array(apLen) : null;

  for (let i = 0; i < n; i++) {
    const frameOffset = cadenceRows[i] * frameSize;

    // Propagate NaN if all pixel values across the entire TPF frame are exactly zero
    // (mirrors TargetPixelFile._aperture_photometry, lightkurve#873).
    let allZero = true;
    for (let pixel = 0; pixel < frameSize; pixel++) {
      if (values[frameOffset + pixel] !== 0) {
        allZero = false;
        break;
      }
    }

    if (allZero || apLen === 0) {
      flux[i] = NaN;
    } else if (fluxMethod === "sum") {
      let sum = 0;
      let hasFinite = false;
      for (let k = 0; k < apLen; k++) {
        const value = values[frameOffset + aperturePixels[k]];
        if (!Number.isNaN(value)) {
          sum = roundFlux(sum + value);
          if (Number.isFinite(value)) hasFinite = true;
        }
      }
      flux[i] = hasFinite ? sum : NaN;
    } else if (fluxMethod === "mean") {
      let sum = 0;
      let count = 0;
      let hasFinite = false;
      for (let k = 0; k < apLen; k++) {
        const value = values[frameOffset + aperturePixels[k]];
        if (!Number.isNaN(value)) {
          sum = roundFlux(sum + value);
          count++;
          if (Number.isFinite(value)) hasFinite = true;
        }
      }
      flux[i] = hasFinite && count > 0 ? roundFlux(sum / count) : NaN;
    } else {
      let hasFinite = false;
      for (let k = 0; k < apLen; k++) {
        const value = values[frameOffset + aperturePixels[k]];
        fluxScratch![k] = value;
        if (Number.isFinite(value)) hasFinite = true;
      }
      flux[i] = hasFinite ? nanMedian(fluxScratch!, apLen, roundFlux) : NaN;
    }

    if (errors == null || apLen === 0) {
      fluxError[i] = NaN;
    } else if (fluxMethod === "sum") {
      let sumSq = 0;
      let hasFinite = false;
      for (let k = 0; k < apLen; k++) {
        const err = errors[frameOffset + aperturePixels[k]];
        if (!Number.isNaN(err)) {
          sumSq = roundError(sumSq + roundError(err * err));
          if (Number.isFinite(err)) hasFinite = true;
        }
      }
      fluxError[i] = hasFinite ? roundError(Math.sqrt(sumSq)) : NaN;
    } else if (fluxMethod === "mean") {
      let sumSq = 0;
      let count = 0;
      let hasFinite = false;
      for (let k = 0; k < apLen; k++) {
        const err = errors[frameOffset + aperturePixels[k]];
        if (!Number.isNaN(err)) {
          sumSq = roundError(sumSq + roundError(err * err));
          count++;
          if (Number.isFinite(err)) hasFinite = true;
        }
      }
      fluxError[i] =
        hasFinite && count > 0 ? roundError(Math.sqrt(roundError(sumSq / count))) : NaN;
    } else {
      let hasFinite = false;
      for (let k = 0; k < apLen; k++) {
        const err = errors[frameOffset + aperturePixels[k]];
        errorSqScratch![k] = Number.isNaN(err) ? NaN : roundError(err * err);
        if (Number.isFinite(err)) hasFinite = true;
      }
      fluxError[i] = hasFinite
        ? roundError(Math.sqrt(nanMedian(errorSqScratch!, apLen, roundError)))
        : NaN;
    }
  }

  return {
    flux,
    fluxError,
    centroidCol,
    centroidRow,
    diagnostics: {
      method: "sap",
      reference,
      resolvedMaskKind,
      aperturePixels,
      fluxMethod,
      centroidMethod,
      warnings,
    },
  };
}
