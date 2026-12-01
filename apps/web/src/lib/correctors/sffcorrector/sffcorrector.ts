/*! Self Flat-Fielding (SFF) corrector adapted from Lightkurve.
 * Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * SFFCorrector:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/sffcorrector.py
 * RegressionCorrector:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * LightCurve.normalize():
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
 */
import type { SffInput, SffOptions, SffResult } from "./sff-types";
import {
  computeWindowPoints,
  createSparseSplineColumns,
  createSplineColumns,
  estimateArclength,
  fitRegressionCoefficients,
  mean,
  median,
  modelUncertainty,
  multiplyColumns,
  percentile,
  populationStd,
  sigmaClip,
  type RegressionFit,
} from "./sff-numerics";

const reference = "lightkurve/SFFCorrector@f762d52b09f0e928b691e4a5700dcb849fcbcb27";
const maxDesignColumns = 2048;
const maxDesignElements = 8_000_000;

function expand(values: Float64Array, indices: readonly number[], length: number): Float64Array {
  const output = new Float64Array(length).fill(NaN);
  for (let row = 0; row < indices.length; row++) {
    output[indices[row]] = values[row];
  }
  return output;
}

function arraySplitMeans(values: Float32Array | Float64Array, sections: number): number[] {
  const n = values.length;
  const quotient = Math.floor(n / sections);
  const remainder = n % sections;
  const means = new Array<number>(sections);
  let start = 0;
  for (let i = 0; i < sections; i++) {
    const size = quotient + (i < remainder ? 1 : 0);
    means[i] = mean(values.subarray(start, start + size));
    start += size;
  }
  return means;
}

function parseAdditionalDesignMatrix(
  matrix: readonly (readonly number[])[] | null | undefined,
  fullLength: number,
  retainedIndices: readonly number[],
): Float64Array[] {
  if (!matrix || matrix.length === 0) return [];
  const rows = matrix.length;
  const retainedLength = retainedIndices.length;
  if (rows !== fullLength && rows !== retainedLength) {
    throw new Error(
      `SFF additional_design_matrix row count (${rows}) must match input length (${fullLength}) or retained cadence count (${retainedLength}).`,
    );
  }
  const cols = matrix[0]?.length ?? 0;
  if (cols === 0) return [];
  for (let r = 0; r < rows; r++) {
    if (matrix[r].length !== cols) {
      throw new Error("SFF additional_design_matrix rows must all have the same column count.");
    }
  }
  const useFullIndex = rows === fullLength;
  const columns = Array.from({ length: cols }, () => new Float64Array(retainedLength));
  for (let row = 0; row < retainedLength; row++) {
    const sourceRow = matrix[useFullIndex ? retainedIndices[row] : row];
    for (let col = 0; col < cols; col++) {
      const value = sourceRow[col];
      if (!Number.isFinite(value)) {
        throw new Error("SFF additional_design_matrix contains non-finite values.");
      }
      columns[col][row] = value;
    }
  }
  return columns;
}

function mapBreakIndexToRetained(
  breakindex: number | readonly number[] | null | undefined,
  fullLength: number,
  retainedIndices: readonly number[],
): number[] | null {
  if (breakindex === null || breakindex === undefined) return null;
  const raw = typeof breakindex === "number" ? [breakindex] : Array.from(breakindex);
  for (const b of raw) {
    if (!Number.isInteger(b) || b < 0 || b >= fullLength) {
      throw new RangeError(
        `SFF \`breakindex\` value ${b} is out of bounds for input length ${fullLength}.`,
      );
    }
  }
  if (raw.length === 0 || (raw.length === 1 && raw[0] === 0)) return [];

  const mapped: number[] = [];
  for (const b of raw) {
    if (b === 0) continue;
    // Binary search for the first retained cadence index >= b.
    let lo = 0;
    let hi = retainedIndices.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (retainedIndices[mid] < b) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && lo < retainedIndices.length) {
      mapped.push(lo);
    }
  }
  return [...new Set(mapped)].sort((a, b) => a - b);
}

/**
 * Browser port of Lightkurve's `SFFCorrector` (Vanderburg & Johnson 2014).
 * Does not mutate input arrays; excluded NaN cadences are preserved as `NaN`
 * in the returned full-length arrays.
 */
export function correctSffLightCurve(input: SffInput, options: SffOptions = {}): SffResult {
  const n = input.time.length;
  if (n < 2) {
    throw new Error("SFF requires at least 2 cadences.");
  }
  if (input.flux.length !== n) {
    throw new Error("SFF input time and flux arrays must have the same length.");
  }
  if (input.fluxError && input.fluxError.length !== n) {
    throw new Error("SFF input fluxError must match time length.");
  }

  const centroidColSource = options.centroid_col ?? input.centroidCol;
  const centroidRowSource = options.centroid_row ?? input.centroidRow;
  if (centroidColSource.length !== n || centroidRowSource.length !== n) {
    throw new Error("SFF centroid_col and centroid_row must match time length.");
  }

  // Match SFFCorrector.correct(): explicitly supplied centroid arrays with NaNs are rejected.
  if (options.centroid_col != null) {
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(options.centroid_col[i])) {
        throw new Error("Centroids contain NaN values.");
      }
    }
  }
  if (options.centroid_row != null) {
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(options.centroid_row[i])) {
        throw new Error("Centroids contain NaN values.");
      }
    }
  }

  const windows = options.windows ?? 20;
  const bins = options.bins ?? 5;
  const timescale = options.timescale ?? 1.5;
  const degree = options.degree ?? 3;
  const restoreTrend = options.restore_trend ?? false;
  const sparse = options.sparse ?? false;
  const sigma = options.sigma ?? 5;
  const iterations = options.niters ?? 5;
  const propagateErrors = options.propagate_errors ?? false;

  if (
    !Number.isInteger(windows) ||
    windows < 1 ||
    !Number.isInteger(bins) ||
    bins < 1 ||
    !Number.isFinite(timescale) ||
    !(timescale > 0) ||
    !Number.isInteger(degree) ||
    degree < 0 ||
    !Number.isFinite(sigma) ||
    !(sigma > 0) ||
    !Number.isInteger(iterations) ||
    iterations < 1
  ) {
    throw new Error("SFF windows, bins, timescale, degree, sigma, or niters settings are invalid.");
  }

  const warnings: string[] = [];
  const warn = (message: string) => {
    if (!warnings.includes(message)) warnings.push(message);
  };
  if (input.mission?.trim().toUpperCase() === "TESS") {
    warn(
      "The SFF correction method is not suitable for use with TESS data, because the spacecraft motion does not proceed along a consistent arc.",
    );
  }

  // Determine whether fluxError has any finite values (matching RegressionCorrector).
  let hasFluxError = false;
  if (input.fluxError) {
    for (let i = 0; i < n; i++) {
      if (Number.isFinite(input.fluxError[i])) {
        hasFluxError = true;
        // Upstream validates the whole raw light curve before centroid rows
        // are removed. A bad uncertainty must not disappear with a centroid.
        if (input.fluxError[i] <= 0) {
          throw new Error(
            "Input light curve contains flux uncertainties smaller than or equal to zero.",
          );
        }
      }
    }
  }

  const retainedIndices: number[] = [];
  const normalizationValues: number[] = [];
  let hadValidFluxCadence = false;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(input.time[i]) || !Number.isFinite(input.flux[i])) continue;
    if (hasFluxError && !Number.isFinite(input.fluxError![i])) continue;
    hadValidFluxCadence = true;
    normalizationValues.push(input.flux[i]);
    if (!Number.isFinite(centroidColSource[i]) || !Number.isFinite(centroidRowSource[i])) continue;
    retainedIndices.push(i);
  }

  if (retainedIndices.length === 0) {
    if (hadValidFluxCadence) {
      throw new Error("Centroids contain NaN values.");
    }
    throw new Error("SFF has no cadences with finite time, flux, and centroids.");
  }
  if (retainedIndices.length < 2) {
    throw new Error("SFF requires at least 2 valid cadences.");
  }

  const m = retainedIndices.length;
  const time = new Float64Array(m);
  const FluxStorage = input.flux instanceof Float32Array ? Float32Array : Float64Array;
  const ErrorStorage = input.fluxError instanceof Float32Array ? Float32Array : Float64Array;
  const rawFlux = new FluxStorage(m);
  const rawErr = new ErrorStorage(m);
  const col = new Float64Array(m);
  const row = new Float64Array(m);

  let minTime = Infinity;
  let maxTime = -Infinity;
  for (let idx = 0; idx < m; idx++) {
    const src = retainedIndices[idx];
    const t = input.time[src];
    time[idx] = t;
    if (t < minTime) minTime = t;
    if (t > maxTime) maxTime = t;
    rawFlux[idx] = input.flux[src];
    col[idx] = centroidColSource[src];
    row[idx] = centroidRowSource[src];
    if (hasFluxError) {
      const err = input.fluxError![src];
      if (!(err > 0)) {
        throw new Error(
          "Input light curve contains flux uncertainties smaller than or equal to zero.",
        );
      }
      rawErr[idx] = err;
    } else {
      rawErr[idx] = 1;
    }
  }
  if (!(maxTime > minTime)) {
    throw new Error("SFF needs observations at distinct times.");
  }

  // Normalize flux if unit is non-empty (matching SFFCorrector.__init__).
  // SFFCorrector normalizes its raw LC in __init__, before correct() removes
  // missing centroid rows. Those rows still contribute to both normalizers.
  const normalizationFlux =
    input.flux instanceof Float32Array
      ? Float32Array.from(normalizationValues)
      : Float64Array.from(normalizationValues);
  const rawMean = mean(normalizationFlux);
  const rawMedian = median(normalizationFlux);
  const hasUnit = Boolean(input.unit && input.unit.trim().length > 0);
  if (hasUnit && rawMedian === 0) {
    throw new Error(
      "Input light curve has NaNs in time or flux. Please remove NaNs before correction.",
    );
  }
  const shouldNormalize = hasUnit && Number.isFinite(rawMedian) && rawMedian !== 0;
  if (hasUnit && !shouldNormalize) {
    warn("SFF skipped flux normalization because the median flux is zero.");
  }
  const normDivisor = shouldNormalize ? rawMedian : 1;
  const rescale = rawMean;

  const workingFlux = new FluxStorage(m);
  // NumPy promotes float32 errors when the normalizing median is float64.
  const NormalizedErrorStorage =
    shouldNormalize && FluxStorage === Float64Array ? Float64Array : ErrorStorage;
  const workingErr = hasFluxError ? new NormalizedErrorStorage(m) : new Float64Array(m).fill(1);
  for (let i = 0; i < m; i++) {
    workingFlux[i] = rawFlux[i] / normDivisor;
    if (hasFluxError) workingErr[i] = rawErr[i] / normDivisor;
    if (hasFluxError && workingErr[i] <= 0) {
      // SFFCorrector constructs RegressionCorrector after normalization. A
      // negative median flips uncertainty signs; squaring those errors in the
      // fit must not hide the invalid normalized light curve.
      throw new Error(
        "Input light curve contains flux uncertainties smaller than or equal to zero.",
      );
    }
  }

  const mappedBreakIndex = mapBreakIndexToRetained(options.breakindex, n, retainedIndices);
  const arclength = estimateArclength(col, row);
  const retainedWindowPoints = computeWindowPoints(col, row, windows, arclength, mappedBreakIndex);

  const buildSpline = sparse ? createSparseSplineColumns : createSplineColumns;

  // Per-window arclength B-spline design matrices.
  const lowerIdx = [0, ...retainedWindowPoints];
  const upperIdx = [...retainedWindowPoints, m];
  const sffColumns: Float64Array[] = [];
  const sffPriorMu: number[] = [];
  const sffPriorSigma: number[] = [];

  for (let w = 0; w < lowerIdx.length; w++) {
    const a = lowerIdx[w];
    const b = upperIdx[w];
    if (b <= a) continue;
    const windowArc = arclength.subarray(a, b);
    const knots: number[] = [];
    for (let k = 1; k < bins; k++) {
      knots.push(percentile(windowArc, k * (100 / bins)));
    }

    const windowValues = new Set<number>();
    for (let i = a; i < b; i++) windowValues.add(arclength[i]);
    const maskedArc = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      maskedArc[i] = windowValues.has(arclength[i]) ? arclength[i] : 0;
    }

    const dmColumns = buildSpline(maskedArc, { knots, degree });
    const windowPriorSigma = 10000 * populationStd(workingFlux.subarray(a, b)) + 1e-6;
    for (const column of dmColumns) {
      sffColumns.push(column);
      sffPriorMu.push(0);
      sffPriorSigma.push(windowPriorSigma);
    }
  }

  // Long-term time spline design matrix.
  const baseline = time[m - 1] - time[0] > 0 ? time[m - 1] - time[0] : maxTime - minTime;
  const nKnots = Math.floor(baseline / timescale);
  const splineColumns = buildSpline(time, { nKnots, degree: 3 });
  const splinePriorMu = arraySplitMeans(workingFlux, nKnots);
  const fluxStd = populationStd(workingFlux);
  const splinePriorSigma = splineColumns.map(() => 1000 * fluxStd + 1e-6);

  // Optional additional design matrix.
  const additionalColumns = parseAdditionalDesignMatrix(
    options.additional_design_matrix,
    n,
    retainedIndices,
  );
  const additionalPriorMu = additionalColumns.map(() => 0);
  const additionalPriorSigma = additionalColumns.map(() => Infinity);

  const allColumns = [...splineColumns, ...sffColumns, ...additionalColumns];
  if (allColumns.length > maxDesignColumns) {
    throw new Error("SFF fit exceeds the browser's 2,048-column limit.");
  }
  if (allColumns.length * m > maxDesignElements) {
    throw new Error("This SFF design matrix exceeds the browser's 8-million-value limit.");
  }

  const priorMu = [...splinePriorMu, ...sffPriorMu, ...additionalPriorMu];
  const priorSigma = [...splinePriorSigma, ...sffPriorSigma, ...additionalPriorSigma];

  let cadenceMask: boolean[];
  if (options.cadence_mask != null) {
    if (options.cadence_mask.length === n) {
      cadenceMask = retainedIndices.map((i) => Boolean(options.cadence_mask![i]));
    } else if (options.cadence_mask.length === m) {
      cadenceMask = Array.from({ length: m }, (_, i) => Boolean(options.cadence_mask![i]));
    } else {
      throw new Error("SFF cadence_mask must match input time length or retained cadence count.");
    }
  } else {
    cadenceMask = new Array<boolean>(m).fill(true);
  }

  let outlierMask = new Array<boolean>(m).fill(false);
  let fit: RegressionFit | undefined;
  for (let iter = 0; iter < iterations; iter++) {
    const tmpMask = cadenceMask.map((on, i) => on && !outlierMask[i]);
    if (!tmpMask.some(Boolean)) {
      throw new Error("No cadences remain in the SFF fit.");
    }
    fit = fitRegressionCoefficients(
      allColumns,
      workingFlux,
      workingErr,
      tmpMask,
      priorMu,
      priorSigma,
      sparse,
    );
    const iterModel = multiplyColumns(allColumns, fit.coefficients, m, sparse);
    const residuals = Float64Array.from(workingFlux, (value, i) => value - iterModel[i]);
    // The reference runtime's Astropy Quantity conversion discards the mask
    // on RegressionCorrector's temporary masked model. Consequently its
    // sigma_clip statistics see every residual, including cadences excluded
    // from fitting. Keep that clipping population separate from tmpMask.
    const clipped = sigmaClip(residuals, new Array<boolean>(m).fill(true), sigma);
    outlierMask = outlierMask.map((on, i) => on || clipped[i]);
  }

  const coefficients = fit!.coefficients;
  const rawModel = multiplyColumns(allColumns, coefficients, m, sparse);
  const modelMedian = median(rawModel);
  const workingModel = Float64Array.from(rawModel, (value) => value - modelMedian);

  const splineCount = splineColumns.length;
  const sffCount = sffColumns.length;
  const workingSplineModel = multiplyColumns(
    splineColumns,
    coefficients.slice(0, splineCount),
    m,
    sparse,
  );
  const workingSffModel = multiplyColumns(
    sffColumns,
    coefficients.slice(splineCount, splineCount + sffCount),
    m,
    sparse,
    true,
  );

  const trendMedian = median(workingSplineModel);
  const workingCorrected = Float64Array.from(
    workingFlux,
    (value, i) =>
      value - workingModel[i] + (restoreTrend ? workingSplineModel[i] - trendMedian : 0),
  );

  const workingModelErr = propagateErrors
    ? modelUncertainty(
        allColumns,
        coefficients,
        fit!.precision,
        fit!.cholesky,
        m,
        options.random_seed,
        sparse,
      )
    : new Float64Array(m);

  const absRescale = Math.abs(rescale);
  const correctedFlux = Float64Array.from(workingCorrected, (value) => value * rescale);
  const roundErrorVariance = workingErr instanceof Float32Array ? Math.fround : (v: number) => v;
  const correctedErr = Float64Array.from(workingErr, (value, i) => {
    if (hasFluxError) {
      // RegressionCorrector squares the observation error in its own dtype,
      // then adds the float64 model variance and takes the square root.
      // Math.hypot skips that intermediate rounding (even with zero model error).
      const variance = roundErrorVariance(value * value) + workingModelErr[i] ** 2;
      return Math.sqrt(variance) * absRescale;
    }
    return propagateErrors ? workingModelErr[i] * absRescale : NaN;
  });

  const model = Float64Array.from(workingModel, (value) => value * rescale);
  const splineModel = Float64Array.from(workingSplineModel, (value) => value * rescale);
  const sffModel = Float64Array.from(workingSffModel, (value) => value * rescale);

  const fitMask = new Array<boolean>(n).fill(false);
  let fitCadences = 0;
  for (let r = 0; r < m; r++) {
    const used = cadenceMask[r] && !outlierMask[r];
    fitMask[retainedIndices[r]] = used;
    if (used) fitCadences++;
  }

  return {
    flux: expand(correctedFlux, retainedIndices, n),
    fluxError: expand(correctedErr, retainedIndices, n),
    diagnostics: {
      method: "sff",
      reference,
      windows,
      bins,
      timescale,
      degree,
      windowPoints: retainedWindowPoints.map((wp) => retainedIndices[wp]),
      arclength: expand(arclength, retainedIndices, n),
      retainedCadenceIndices: retainedIndices,
      fitCadences,
      excludedCadences: n - fitCadences,
      iterations,
      model: expand(model, retainedIndices, n),
      splineModel: expand(splineModel, retainedIndices, n),
      sffModel: expand(sffModel, retainedIndices, n),
      fitMask,
      warnings,
    },
  };
}
