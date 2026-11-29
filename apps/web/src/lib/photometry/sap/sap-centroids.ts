/*! Centroid estimation adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * Quadratic centroid estimator (Vakili & Hogg 2016, arXiv:1610.05873):
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/utils.py#L600-L701
 * TargetPixelFile.estimate_centroids:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py#L783-L866
 */
import type { SapCentroidMethod, SapCentroids, SapPixelFrames } from "./sap-types";

/**
 * Fits a 2D second-order polynomial P(x, y) = a + b*x + c*y + d*x^2 + e*x*y + f*y^2
 * to the 3x3 patch centered on the brightest unmasked pixel and returns its analytical
 * peak [column, row] in local frame coordinates, or [NaN, NaN] if the fit fails.
 *
 * Follows upstream `lightkurve.utils.centroid_quadratic`: when `mask` is provided,
 * `true` marks pixels included in the aperture and `false` excludes them (set to NaN).
 */
export function centroidQuadratic(
  data: ArrayLike<number>,
  width: number,
  height: number,
  mask: readonly boolean[] | null = null,
  offset = 0,
): [number, number] {
  const size = width * height;
  if (mask !== null && mask.length !== size) {
    throw new Error(`Aperture mask length ${mask.length} does not match frame size ${size}.`);
  }
  if (width < 3 || height < 3) {
    return [NaN, NaN];
  }

  let bestIdx = -1;
  let bestVal = -Infinity;
  for (let i = 0; i < size; i++) {
    if (mask !== null && !mask[i]) continue;
    const value = data[offset + i];
    if (Number.isNaN(value)) continue;
    if (bestIdx === -1 || value > bestVal) {
      bestVal = value;
      bestIdx = i;
    }
  }
  if (bestIdx === -1) {
    return [NaN, NaN];
  }

  let yy = Math.floor(bestIdx / width);
  let xx = bestIdx % width;
  if (yy < 1) yy = 1;
  if (xx < 1) xx = 1;
  if (yy > height - 2) yy = height - 2;
  if (xx > width - 2) xx = width - 2;

  const z = new Float64Array(9);
  let validSum = 0;
  let validCount = 0;
  let hasNaN = false;
  let patchIndex = 0;
  for (let dy = -1; dy <= 1; dy++) {
    const rowStart = (yy + dy) * width;
    for (let dx = -1; dx <= 1; dx++) {
      const pixelIndex = rowStart + (xx + dx);
      const value = mask !== null && !mask[pixelIndex] ? NaN : data[offset + pixelIndex];
      z[patchIndex++] = value;
      if (Number.isNaN(value)) {
        hasNaN = true;
      } else {
        validSum += value;
        validCount++;
      }
    }
  }

  if (hasNaN) {
    if (validCount === 0) return [NaN, NaN];
    const patchMean = validSum / validCount;
    for (let i = 0; i < 9; i++) {
      if (Number.isNaN(z[i])) z[i] = patchMean;
    }
  }

  // Exact pseudoinverse (A^T A)^-1 A^T for the fixed 3x3 design matrix A
  // from Vakili & Hogg (2016), Equations 20-21:
  //   b = (-z0 + z2 - z3 + z5 - z6 + z8) / 6
  //   c = (-z0 - z1 - z2 + z6 + z7 + z8) / 6
  //   d = (z0 - 2*z1 + z2 + z3 - 2*z4 + z5 + z6 - 2*z7 + z8) / 6
  //   e = (z0 - z2 - z6 + z8) / 4
  //   f = (z0 + z1 + z2 - 2*z3 - 2*z4 - 2*z5 + z6 + z7 + z8) / 6
  const b = (-z[0] + z[2] - z[3] + z[5] - z[6] + z[8]) / 6;
  const c = (-z[0] - z[1] - z[2] + z[6] + z[7] + z[8]) / 6;
  const d = (z[0] - 2 * z[1] + z[2] + z[3] - 2 * z[4] + z[5] + z[6] - 2 * z[7] + z[8]) / 6;
  const e = (z[0] - z[2] - z[6] + z[8]) / 4;
  const f = (z[0] + z[1] + z[2] - 2 * z[3] - 2 * z[4] - 2 * z[5] + z[6] + z[7] + z[8]) / 6;

  const det = 4 * d * f - e * e;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-6) {
    return [NaN, NaN];
  }
  const xm = -(2 * f * b - c * e) / det;
  const ym = -(2 * d * c - b * e) / det;
  return [xx + xm, yy + ym];
}

/**
 * Estimates flux center-of-mass centroids from 2D image moments inside `apertureMask`.
 * Mirrors `TargetPixelFile._estimate_centroids_via_moments`.
 */
export function estimateCentroidsMoments(
  frames: SapPixelFrames,
  apertureMask: readonly boolean[],
): SapCentroids {
  const { width, height, values, cadenceRows } = frames;
  const frameSize = width * height;
  if (apertureMask.length !== frameSize) {
    throw new Error(
      `Aperture mask length ${apertureMask.length} does not match frame size ${frameSize}.`,
    );
  }
  const colOffset = frames.column ?? 0;
  const rowOffset = frames.row ?? 0;

  const selectedIndices: number[] = [];
  const selectedCols: number[] = [];
  const selectedRows: number[] = [];
  for (let pixel = 0; pixel < frameSize; pixel++) {
    if (!apertureMask[pixel]) continue;
    selectedIndices.push(pixel);
    selectedCols.push(colOffset + (pixel % width));
    selectedRows.push(rowOffset + Math.floor(pixel / width));
  }

  const n = cadenceRows.length;
  const centroidCol = new Float64Array(n);
  const centroidRow = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const frameOffset = cadenceRows[i] * frameSize;
    let totalFlux = 0;
    let colSum = 0;
    let rowSum = 0;
    for (let k = 0; k < selectedIndices.length; k++) {
      const value = values[frameOffset + selectedIndices[k]];
      if (Number.isNaN(value)) continue;
      totalFlux += value;
      colSum += selectedCols[k] * value;
      rowSum += selectedRows[k] * value;
    }
    centroidCol[i] = colSum / totalFlux;
    centroidRow[i] = rowSum / totalFlux;
  }

  return { centroidCol, centroidRow };
}

/**
 * Estimates centroids per cadence by fitting a 2D quadratic to the 3x3 patch
 * centered on the brightest pixel inside `apertureMask`.
 * Mirrors `TargetPixelFile._estimate_centroids_via_quadratic`.
 */
export function estimateCentroidsQuadratic(
  frames: SapPixelFrames,
  apertureMask: readonly boolean[],
): SapCentroids {
  const { width, height, values, cadenceRows } = frames;
  const frameSize = width * height;
  if (apertureMask.length !== frameSize) {
    throw new Error(
      `Aperture mask length ${apertureMask.length} does not match frame size ${frameSize}.`,
    );
  }
  const colOffset = frames.column ?? 0;
  const rowOffset = frames.row ?? 0;
  const n = cadenceRows.length;
  const centroidCol = new Float64Array(n);
  const centroidRow = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const [col, row] = centroidQuadratic(
      values,
      width,
      height,
      apertureMask,
      cadenceRows[i] * frameSize,
    );
    centroidCol[i] = col + colOffset;
    centroidRow[i] = row + rowOffset;
  }

  return { centroidCol, centroidRow };
}

/**
 * Estimates stellar centroids inside `apertureMask` using `'moments'` or `'quadratic'`.
 * Mirrors `TargetPixelFile.estimate_centroids`.
 */
export function estimateCentroids(
  frames: SapPixelFrames,
  apertureMask: readonly boolean[],
  method: SapCentroidMethod = "moments",
): SapCentroids {
  if (method === "moments") {
    return estimateCentroidsMoments(frames, apertureMask);
  }
  if (method === "quadratic") {
    return estimateCentroidsQuadratic(frames, apertureMask);
  }
  throw new Error("`centroid_method` must be one of 'moments' or 'quadratic'.");
}
