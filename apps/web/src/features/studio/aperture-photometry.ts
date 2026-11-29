import type { FitsPixelFrames } from "./fits";

/** Select from the median image, using population standard deviation across finite pixels. */
export function selectBrightPixels(image: Float64Array, sigma: number) {
  const finite = Array.from(image)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  if (!finite.length || !Number.isFinite(sigma) || sigma < 0) {
    return { indices: [] as number[], median: NaN, standardDeviation: NaN, cutoff: NaN };
  }

  const middle = Math.floor(finite.length / 2);
  const median = finite.length % 2 ? finite[middle] : finite[middle - 1] / 2 + finite[middle] / 2;
  // Welford's algorithm avoids cancellation for large background offsets.
  let mean = 0;
  let sumSquares = 0;
  for (const [index, value] of finite.entries()) {
    const delta = value - mean;
    mean += delta / (index + 1);
    sumSquares += delta * (value - mean);
  }
  const standardDeviation = Math.sqrt(sumSquares / finite.length);
  const cutoff = median + sigma * standardDeviation;
  const indices: number[] = [];
  for (let index = 0; index < image.length; index++) {
    if (Number.isFinite(image[index]) && image[index] > cutoff) indices.push(index);
  }
  return { indices, median, standardDeviation, cutoff };
}

/** Sum the aperture at each observation cadence, preserving its FITS row mapping. */
export function sumApertureFlux(frames: FitsPixelFrames, indices: readonly number[]) {
  const frameSize = frames.width * frames.height;
  const unique = [...new Set(indices)];
  if (unique.some((index) => !Number.isInteger(index) || index < 0 || index >= frameSize)) {
    throw new RangeError("Aperture contains an invalid pixel index.");
  }
  return Float64Array.from(frames.cadenceRows, (row) => {
    let sum = 0;
    let count = 0;
    for (const index of unique) {
      const value = frames.values[row * frameSize + index];
      if (Number.isFinite(value)) {
        sum += value;
        count++;
      }
    }
    return count ? sum : NaN;
  });
}
