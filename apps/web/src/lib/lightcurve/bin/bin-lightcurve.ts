import type { FluxInput } from "../light-curve-data";

/** Many-to-one lineage: bin i owns memberSourceIndices[memberOffsets[i]..memberOffsets[i+1]). */
export interface BinnedLightCurve {
  time: Float64Array;
  flux: Float64Array;
  fluxError: Float64Array;
  counts: Uint32Array;
  memberOffsets: Uint32Array;
  memberSourceIndices: Uint32Array;
  binSize: number;
  binStart: number;
}

/** Equal-duration means and RMS uncertainties, matching Lightkurve FoldedLightCurve.bin.
 * Independent implementation of the documented behavior (including empty bins and
 * right-closed edges); reference: Lightkurve 2.6.0, MIT:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
 */
export function binLightCurve(input: FluxInput, binSize: number): BinnedLightCurve {
  if (!(binSize > 0) || !Number.isFinite(binSize))
    throw new Error("Bin size must be finite and positive, in days.");
  const n = input.time.length;
  if (
    input.flux.length !== n ||
    input.sourceIndices.length !== n ||
    (input.fluxError && input.fluxError.length !== n)
  )
    throw new Error("Binning requires aligned columns.");
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(input.time[i]) || (i > 0 && input.time[i] < input.time[i - 1]))
      throw new Error("Binning requires finite sorted times.");
  }
  const binStart = n ? input.time[0] : 0;
  const size = n ? Math.max(1, Math.ceil((input.time[n - 1] - binStart) / binSize)) : 0;
  if (size > 100_000) throw new Error("Choose a larger bin size (maximum 100,000 bins).");
  const time = Float64Array.from({ length: size }, (_, i) => binStart + (i + 0.5) * binSize);
  const flux = new Float64Array(size).fill(NaN);
  const fluxError = new Float64Array(size).fill(NaN);
  const counts = new Uint32Array(size);
  const memberOffsets = new Uint32Array(size + 1);
  const useErrors = input.fluxError?.some(Number.isFinite) ?? false;
  let row = 0;
  for (let bin = 0; bin < size; bin++) {
    memberOffsets[bin] = row;
    const end = binStart + (bin + 1) * binSize;
    let total = 0,
      finite = 0,
      errorSquares = 0,
      finiteErrors = 0;
    const start = row;
    while (row < n && (input.time[row] <= end || bin === size - 1)) {
      if (Number.isFinite(input.flux[row])) {
        total += input.flux[row];
        finite++;
      }
      const error = input.fluxError?.[row];
      if (error !== undefined && Number.isFinite(error)) {
        errorSquares += error * error;
        finiteErrors++;
      }
      row++;
    }
    counts[bin] = row - start;
    if (finite) flux[bin] = total / finite;
    if (useErrors) {
      if (finiteErrors) fluxError[bin] = Math.sqrt(errorSquares / finiteErrors);
    } else if (finite) {
      let variance = 0;
      for (let i = start; i < row; i++)
        if (Number.isFinite(input.flux[i])) variance += (input.flux[i] - flux[bin]) ** 2;
      fluxError[bin] = Math.sqrt(variance / finite);
    }
  }
  memberOffsets[size] = row;
  return {
    time,
    flux,
    fluxError,
    counts,
    memberOffsets,
    memberSourceIndices: input.sourceIndices.slice(),
    binSize,
    binStart,
  };
}
