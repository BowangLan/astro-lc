import { splitFoldDays, elapsedFoldSeconds } from "../fold/fold-time-arithmetic";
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
 * Boundary construction follows Astropy 8.0.3 (BSD-3-Clause; LICENSE-ASTROPY):
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/binned.py
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/downsample.py
 * Independent reductions include empty bins and
 * start precedence on non-overlapping bins; reference: Lightkurve 2.6.0, MIT:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
 */
export function binLightCurve(input: FluxInput, binSize: number): BinnedLightCurve {
  const binSeconds = binSize * 86400;
  if (!(binSize > 0) || !Number.isFinite(binSeconds))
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
  const origin = splitFoldDays(binStart);
  const add = (a: readonly [number, number], b: readonly [number, number]) =>
    splitFoldDays(a[0] + b[0], a[1] + b[1]);
  const relative = (a: readonly [number, number]) => {
    const [day, fraction] = splitFoldDays(a[0] - origin[0], a[1] - origin[1]);
    return day * 86400 + fraction * 86400;
  };
  const size = n
    ? Math.max(1, Math.ceil(elapsedFoldSeconds(input.time[n - 1], origin) / binSeconds))
    : 0;
  if (!Number.isFinite(size) || size > 100_000)
    throw new Error("Choose a larger bin size (maximum 100,000 bins).");
  const width = splitFoldDays(binSize),
    halfWidth = splitFoldDays(binSize * 0.5);
  const starts: number[] = [],
    ends: number[] = [];
  const time = new Float64Array(size);
  let cumulative = 0;
  for (let i = 0; i < size; i++) {
    const start = add(origin, splitFoldDays(cumulative));
    starts.push(relative(start));
    ends.push(relative(add(start, width)));
    const midpoint = add(start, halfWidth);
    time[i] = midpoint[0] + midpoint[1];
    if (!Number.isFinite(starts[i]) || !Number.isFinite(ends[i]) || !Number.isFinite(time[i]))
      throw new Error("Bin boundaries and midpoints must be finite.");
    cumulative += binSize;
  }
  const startPrecedence = starts.slice(1).every((start, i) => start >= ends[i]);
  const members: number[] = [],
    membership: number[] = [];
  let endIndex = 0,
    startIndex = 0;
  for (let row = 0; row < n; row++) {
    const t = elapsedFoldSeconds(input.time[row], origin);
    if (!size || t < starts[0] || t > ends[size - 1]) continue;
    while (endIndex + 1 < size && ends[endIndex] < t) endIndex++;
    while (startIndex + 1 < size && starts[startIndex + 1] <= t) startIndex++;
    const bin = startPrecedence ? Math.max(endIndex, startIndex) : endIndex;
    if (t < starts[bin]) continue;
    members.push(row);
    membership.push(bin);
  }
  const flux = new Float64Array(size).fill(NaN);
  const fluxError = new Float64Array(size).fill(NaN);
  const counts = new Uint32Array(size);
  const memberOffsets = new Uint32Array(size + 1);
  const useErrors = input.fluxError?.some(Number.isFinite) ?? false;
  let row = 0;
  for (let bin = 0; bin < size; bin++) {
    memberOffsets[bin] = row;
    let total = 0,
      finite = 0,
      errorSquares = 0,
      finiteErrors = 0;
    const start = row;
    while (row < members.length && membership[row] === bin) {
      const inputRow = members[row];
      if (!Number.isNaN(input.flux[inputRow])) {
        total += input.flux[inputRow];
        finite++;
      }
      const error = input.fluxError?.[inputRow];
      if (error !== undefined && !Number.isNaN(error)) {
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
        if (!Number.isNaN(input.flux[members[i]]))
          variance += (input.flux[members[i]] - flux[bin]) ** 2;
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
    memberSourceIndices: Uint32Array.from(members, (row) => input.sourceIndices[row]),
    binSize,
    binStart,
  };
}
