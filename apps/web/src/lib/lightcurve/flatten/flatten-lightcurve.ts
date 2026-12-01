/*! Gap-aware iterative flattening adapted from Lightkurve, MIT License; see LICENSE.
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
 * Linear interpolation evaluation adapted from SciPy 1.18.1, BSD-3-Clause;
 * see SCIPY-LICENSE.
 * https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_interpolate.py
 * The Savitzky–Golay polynomial projection is independently implemented here.
 */
import type { FluxInput } from "../light-curve-data";
import { median, solveLinear } from "../../periodogram/period-search/period-search-numerics";

export interface FlattenOptions {
  windowLength?: number;
  polyorder?: number;
  breakTolerance?: number | null;
  iterations?: number;
  sigma?: number;
}

/** Preserves every input row. Rejected fit samples receive interpolated trends. */
export function flattenLightCurve(input: FluxInput, options: FlattenOptions = {}) {
  const window = options.windowLength ?? 101;
  const order = options.polyorder ?? 2;
  const iterations = options.iterations ?? 3;
  const sigma = options.sigma ?? 3;
  const breakTolerance = options.breakTolerance === null ? NaN : (options.breakTolerance ?? 5);
  if (!Number.isInteger(window) || window < 3 || window % 2 !== 1 || window > 1001) {
    throw new Error("Flatten window must be an odd integer between 3 and 1001 cadences.");
  }
  if (!Number.isInteger(order) || order < 0 || order >= window || order > 5) {
    throw new Error(
      "Flatten polynomial order must be between 0 and 5 and below the window length.",
    );
  }
  if (!Number.isInteger(iterations) || iterations < 1 || iterations > 20)
    throw new Error("Flatten iterations must be an integer between 1 and 20.");
  if (!(sigma > 0) || !Number.isFinite(sigma))
    throw new Error("Flatten sigma must be finite and positive.");
  if (
    options.breakTolerance !== null &&
    (!(breakTolerance > 0) || !Number.isFinite(breakTolerance))
  )
    throw new Error("Flatten gap tolerance must be finite and positive, or null.");
  const n = input.time.length;
  if (
    input.flux.length !== n ||
    input.sourceIndices.length !== n ||
    (input.fluxError && input.fluxError.length !== n)
  )
    throw new Error("Flux columns must have matching lengths.");
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(input.time[i]) || (i > 0 && input.time[i] < input.time[i - 1]))
      throw new Error("Flattening requires finite timestamps sorted in ascending order.");
  }
  const trend = new Float64Array(n);
  if (!n) return { curve: { ...input, flux: new Float64Array() }, trend };
  const finite = Array.from(input.flux).filter(Number.isFinite);
  if (!finite.length) throw new Error("No finite samples remain for flattening.");
  const globalCenter = median(finite);
  const globalMean = finite.reduce((sum, value) => sum + value / finite.length, 0);
  const globalStd = Math.sqrt(
    finite.reduce((sum, value) => sum + (value - globalMean) ** 2 / finite.length, 0),
  );
  // Exclude global excursions before the first polynomial fit, as upstream does.
  const kept = Uint8Array.from(input.flux, (value) =>
    Number.isFinite(value) && Math.abs(value - globalCenter) <= sigma * globalStd ? 1 : 0,
  );
  const weights = new Map<string, number[]>();
  function coefficients(size: number, offset: number): number[] {
    const degree = Math.min(order, size - 1),
      key = `${size}:${degree}:${offset}`;
    const cached = weights.get(key);
    if (cached) return cached;
    const center = (size - 1) / 2,
      scale = Math.max(center, 1);
    const basis = Array.from({ length: size }, (_, j) =>
      Array.from({ length: degree + 1 }, (_, k) => ((j - center) / scale) ** k),
    );
    const normal = Array.from({ length: degree + 1 }, (_, j) =>
      Array.from({ length: degree + 1 }, (_, k) =>
        basis.reduce((sum, row) => sum + row[j] * row[k], 0),
      ),
    );
    const evaluation = Array.from(
      { length: degree + 1 },
      (_, k) => ((offset - center) / scale) ** k,
    );
    const projection = solveLinear(normal, evaluation);
    if (!projection) throw new Error("Could not fit the flattening polynomial.");
    const result = basis.map((row) =>
      row.reduce((sum, value, k) => sum + value * projection[k], 0),
    );
    weights.set(key, result);
    return result;
  }
  for (let iteration = 0; iteration < iterations; iteration++) {
    const rows: number[] = [];
    for (let i = 0; i < n; i++) if (kept[i]) rows.push(i);
    if (!rows.length) throw new Error("No finite samples remain for flattening.");
    const gaps = rows.slice(1).map((row, i) => input.time[row] - input.time[rows[i]]);
    const gapLimit = breakTolerance * median(gaps);
    const fitted = new Float64Array(rows.length);
    let segmentStart = 0;
    for (let end = 1; end <= rows.length; end++) {
      if (end < rows.length && !(input.time[rows[end]] - input.time[rows[end - 1]] > gapLimit))
        continue;
      const size = end - segmentStart;
      if (size < window || size < breakTolerance) {
        const baseline = median(rows.slice(segmentStart, end).map((row) => input.flux[row]));
        fitted.fill(baseline, segmentStart, end);
      } else {
        const half = (window - 1) / 2;
        for (let j = segmentStart; j < end; j++) {
          const start = Math.max(segmentStart, Math.min(j - half, end - window));
          const coeff = coefficients(window, j - start);
          let value = 0;
          for (let k = 0; k < window; k++) value += coeff[k] * input.flux[rows[start + k]];
          fitted[j] = value;
        }
      }
      segmentStart = end;
    }
    const residuals = rows.map((row, j) => input.flux[row] - fitted[j]);
    const mean = residuals.reduce((sum, value) => sum + value / residuals.length, 0);
    const std = Math.sqrt(
      residuals.reduce((sum, value) => sum + (value - mean) ** 2 / residuals.length, 0),
    );
    const anchors: number[] = [];
    let changed = false;
    rows.forEach((row, j) => {
      if (Math.abs(residuals[j]) < sigma * std + 1e-14) anchors.push(j);
      else {
        kept[row] = 0;
        changed = true;
      }
    });
    if (!anchors.length)
      throw new Error("No usable trend samples remain after flattening sigma clipping.");
    // Interpolate only retained fit samples, including on the final iteration.
    // Extrapolate linearly at either edge rather than clamping a sloping trend.
    let right = 1;
    for (let i = 0; i < n; i++) {
      if (anchors.length === 1) {
        trend[i] = fitted[anchors[0]];
        continue;
      }
      while (right < anchors.length - 1 && input.time[rows[anchors[right]]] < input.time[i])
        right++;
      const leftAnchor = anchors[right - 1],
        rightAnchor = anchors[right];
      const leftTime = input.time[rows[leftAnchor]],
        rightTime = input.time[rows[rightAnchor]],
        delta = rightTime - leftTime;
      // SciPy's interp1d uses two independently computed de Boor weights,
      // including for extrapolation. Rewriting as left + fraction * (right -
      // left), or using 1 - fraction, changes its floating-point evaluation.
      trend[i] =
        delta > 0
          ? ((input.time[i] - leftTime) / delta) * fitted[rightAnchor] +
            ((rightTime - input.time[i]) / delta) * fitted[leftAnchor]
          : fitted[leftAnchor];
    }
    if (!changed) break;
  }
  for (const value of trend)
    if (!Number.isFinite(value) || value === 0)
      throw new Error(
        "Flattening produced a zero or non-finite trend. Disable Flatten or choose a different window.",
      );
  return {
    curve: {
      ...input,
      flux: Float64Array.from(input.flux, (value, i) => value / trend[i]),
      fluxError: input.fluxError
        ? Float64Array.from(input.fluxError, (value, i) => value / trend[i])
        : undefined,
    },
    trend,
  };
}
