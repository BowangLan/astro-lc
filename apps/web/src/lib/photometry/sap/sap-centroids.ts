/*! Centroid estimation adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * Quadratic centroid estimator (Vakili & Hogg 2016, arXiv:1610.05873):
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/utils.py#L600-L701
 * TargetPixelFile.estimate_centroids:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py#L783-L866
 */
import type { SapCentroidMethod, SapCentroids, SapPixelFrames } from "./sap-types";
import { pairwiseSum, sourceRound } from "./sap-numerics";
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";

/** Reproduce the native 6x9 row-major matrix/vector reduction used for the
 * fixed quadratic inverse. Its two SIMD lanes fuse their first eight products;
 * the scalar ninth product is added to the high lane before horizontal addition.
 * Fusing that tail, or adding it after the lanes are combined, changes fitted
 * coefficients under cancellation. This is a fixed-size numerical kernel, not
 * a correction based on any target's measured output.
 */
function quadraticDot(row: readonly number[], patch: Float64Array): number {
  let low = 0;
  let high = 0;
  for (let i = 0; i < 8; i += 2) {
    low = fusedMultiplyAdd(row[i], patch[i], low);
    high = fusedMultiplyAdd(row[i + 1], patch[i + 1], high);
  }
  return low + (high + row[8] * patch[8]);
}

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
        validCount++;
      }
    }
  }

  if (hasNaN) {
    if (validCount === 0) return [NaN, NaN];
    const round = sourceRound(data);
    const patchMean = round(
      pairwiseSum(
        Float64Array.from(z, (value) => (Number.isNaN(value) ? 0 : value)),
        0,
        9,
        round,
      ) / validCount,
    );
    for (let i = 0; i < 9; i++) {
      if (Number.isNaN(z[i])) z[i] = patchMean;
    }
  }

  // Use the computed upstream inverse, rather than algebraically simplifying
  // it to rational expressions: cancellation can change a degenerate fit.
  const coefficients = [
    [-1 / 6, 0, 1 / 6, -1 / 6, 0, 1 / 6, -1 / 6, 0, 1 / 6],
    [-1 / 6, -1 / 6, -1 / 6, 0, 0, 0, 1 / 6, 1 / 6, 1 / 6],
    [
      0.16666666666666669,
      -1 / 3,
      0.16666666666666669,
      0.16666666666666669,
      -1 / 3,
      0.16666666666666669,
      0.16666666666666669,
      -1 / 3,
      0.16666666666666669,
    ],
    [0.25, 0, -0.25, 0, 0, 0, -0.25, 0, 0.25],
    [
      0.16666666666666669,
      0.16666666666666669,
      0.16666666666666669,
      -1 / 3,
      -1 / 3,
      -1 / 3,
      0.16666666666666669,
      0.16666666666666669,
      0.16666666666666669,
    ],
  ].map((row) => quadraticDot(row, z));
  const [b, c, d, e, f] = coefficients;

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
  for (let pixel = 0; pixel < frameSize; pixel++) {
    if (!apertureMask[pixel]) continue;
    selectedIndices.push(pixel);
  }

  const n = cadenceRows.length;
  const centroidCol = new Float64Array(n);
  const centroidRow = new Float64Array(n);
  const roundFlux = sourceRound(values);
  const weightedCols = new Float64Array(frameSize);
  const weightedRows = new Float64Array(frameSize);

  for (let i = 0; i < n; i++) {
    const frameOffset = cadenceRows[i] * frameSize;
    let totalFlux = 0;
    for (let k = 0; k < selectedIndices.length; k++) {
      const value = values[frameOffset + selectedIndices[k]];
      if (Number.isNaN(value)) continue;
      totalFlux = roundFlux(totalFlux + value);
    }
    for (let pixel = 0; pixel < frameSize; pixel++) {
      const value = values[frameOffset + pixel];
      const col = (colOffset + (pixel % width)) * Number(apertureMask[pixel]) * value;
      const row = (rowOffset + Math.floor(pixel / width)) * Number(apertureMask[pixel]) * value;
      weightedCols[pixel] = Number.isNaN(col) ? 0 : col;
      weightedRows[pixel] = Number.isNaN(row) ? 0 : row;
    }
    const colSum = pairwiseSum(weightedCols);
    const rowSum = pairwiseSum(weightedRows);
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
    let hasUnmaskedValue = false;
    for (let pixel = 0; pixel < frameSize; pixel++) {
      if (apertureMask[pixel] && !Number.isNaN(values[cadenceRows[i] * frameSize + pixel])) {
        hasUnmaskedValue = true;
        break;
      }
    }
    // Native np.nanargmax raises before fitting when the masked image is all
    // NaN. Keep the standalone helper's defensive return contract, while the
    // Lightkurve extraction entry point preserves native failure semantics.
    if (!hasUnmaskedValue) throw new Error("All-NaN slice encountered");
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
