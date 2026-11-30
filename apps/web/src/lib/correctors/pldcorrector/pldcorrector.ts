/*! PLD numerical stages adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE. Production notices: pld-third-party-notices.txt.
 * Sources pinned to the port's reference revision:
 * PLDCorrector:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/pldcorrector.py
 * RegressionCorrector uncertainty propagation:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 * TargetPixelFile aperture masks and photometry:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */
import type { PldInput, PldPixelFrames, PldMask, PldOptions, PldResult } from "./pld-types";
import { numpyUniformRandom } from "./pld-pca";
import {
  median,
  populationStd,
  float32PopulationStd,
  principalComponents,
  splineColumns,
  sparseSplineColumns,
  fitCoefficients,
  multiplyColumns,
  modelUncertainty,
  sigmaClip,
} from "./pld-numerics";

const reference = "lightkurve/PLDCorrector@f762d52b09f0e928b691e4a5700dcb849fcbcb27";

/** Robust threshold and four-connected region selection used by TargetPixelFile. */
export function thresholdPldPixels(
  image: Float64Array,
  width: number,
  height: number,
  threshold = 3,
  closestToCenter = true,
) {
  const center = median(image);
  const mad = median(Float64Array.from(image, (value) => Math.abs(value - center)));
  const cutoff = center + 1.4826 * mad * threshold;
  const selected = Array.from(image, (value) => (Number.isNaN(value) ? 0 : value) >= cutoff);
  if (!closestToCenter) return selected.flatMap((on, index) => (on ? [index] : []));
  let closest = -1;
  let distance = Infinity;
  selected.forEach((on, index) => {
    const d = Math.hypot((index % width) - width / 2, Math.floor(index / width) - height / 2);
    if (on && d < distance) {
      distance = d;
      closest = index;
    }
  });
  if (closest === -1) return [];
  const visited = new Set<number>([closest]);
  const queue = [closest];
  for (let cursor = 0; cursor < queue.length; cursor++) {
    const i = queue[cursor];
    const col = i % width;
    const row = Math.floor(i / width);
    for (const next of [
      col > 0 ? i - 1 : -1,
      col + 1 < width ? i + 1 : -1,
      row > 0 ? i - width : -1,
      row + 1 < height ? i + width : -1,
    ]) {
      if (next >= 0 && selected[next] && !visited.has(next)) {
        visited.add(next);
        queue.push(next);
      }
    }
  }
  return [...visited].sort((a, b) => a - b);
}

function medianImage(frames: PldPixelFrames, cadenceRows: Uint32Array) {
  const size = frames.width * frames.height;
  const round = frames.values instanceof Float32Array ? Math.fround : (value: number) => value;
  return Float64Array.from({ length: size }, (_, pixel) =>
    round(median(Float64Array.from(cadenceRows, (row) => frames.values[row * size + pixel]))),
  );
}

function parseMask(mask: PldMask | null, image: Float64Array, frames: PldPixelFrames) {
  const size = frames.width * frames.height;
  let pixels: number[];
  if (mask === null || mask === "all") pixels = Array.from({ length: size }, (_, i) => i);
  else if (mask === "threshold") pixels = thresholdPldPixels(image, frames.width, frames.height);
  else if (mask === "background") {
    const source = new Set(thresholdPldPixels(image, frames.width, frames.height, 0, false));
    pixels = Array.from({ length: size }, (_, i) => i).filter((i) => !source.has(i));
  } else if (mask === "empty") pixels = [];
  else if (mask === "pipeline") {
    pixels = frames.pipelineMask
      ? Array.from(frames.pipelineMask).flatMap((on, i) => (on ? [i] : []))
      : Array.from({ length: size }, (_, i) => i);
    if (!pixels.length) throw new Error("The pipeline aperture is missing or empty.");
  } else if (Array.isArray(mask)) {
    if (typeof mask[0] === "boolean") {
      if (mask.length !== size) throw new Error("PLD mask shape does not match the pixel image.");
      pixels = mask.flatMap((on, i) => (on ? [i] : []));
    } else pixels = [...new Set(mask as readonly number[])].sort((a, b) => a - b);
  } else throw new Error("Unsupported PLD pixel mask.");
  if (pixels.some((i) => !Number.isInteger(i) || i < 0 || i >= size))
    throw new RangeError("Aperture contains an invalid pixel index.");
  return pixels;
}

function readRegressors(
  frames: PldPixelFrames,
  rows: Uint32Array,
  pixels: number[],
  divisor?: Float64Array,
) {
  const size = frames.width * frames.height;
  const round = frames.values instanceof Float32Array ? Math.fround : (value: number) => value;
  const vectors = Array.from(rows, (row, i) =>
    pixels.map((pixel) => round(frames.values[row * size + pixel] / (divisor?.[i] ?? 1))),
  );
  const finite = vectors[0]?.map(Number.isFinite) ?? [];
  if (vectors.some((row) => row.some((value, col) => Number.isFinite(value) !== finite[col])))
    throw new Error(
      "PLD requires the same regressor pixels to be finite at every retained cadence.",
    );
  // Preserve physical pixel identity. Compacting each row independently can
  // splice different pixels into one predictor and remove real transit signals.
  return finite.flatMap((selected, col) =>
    selected ? [Float64Array.from(vectors, (row) => row[col])] : [],
  );
}

function products(columns: Float64Array[], order: number, rows: number) {
  const result: Float64Array[] = [];
  function visit(from: number, remaining: number, value: Float64Array) {
    if (!remaining) {
      result.push(value);
      return;
    }
    for (let i = from; i < columns.length; i++) {
      if (result.length >= 2048)
        throw new Error("PLD polynomial expansion exceeds the browser's 2,048-column limit.");
      visit(
        i,
        remaining - 1,
        Float64Array.from(value, (v, row) => v * columns[i][row]),
      );
    }
  }
  visit(0, order, new Float64Array(rows).fill(1));
  return result;
}

/** Bound every dense allocation before materializing regressors or splines. */
function preflightDesign(
  rows: number,
  knots: number,
  order: number,
  components: number,
  pldPixels: number,
  backgroundPixels: number,
) {
  const maxColumns = 2048;
  const maxElements = 8_000_000;
  const check = (columns: number) => {
    if (!Number.isSafeInteger(columns) || columns > maxColumns)
      throw new Error("PLD fit exceeds the browser's 2,048-column limit.");
    if (rows * columns > maxElements)
      throw new Error("This PLD design matrix exceeds the browser's 8-million-value limit.");
  };
  // The sparse reference has at most n_knots + 1 columns, including its constant.
  check(knots + 1);
  if (rows * Math.max(pldPixels, backgroundPixels) > maxElements)
    throw new Error("This PLD design matrix exceeds the browser's 8-million-value limit.");
  const base = Math.min(components, pldPixels);
  let modelColumns = knots + 1 + Math.min(components, backgroundPixels);
  check(modelColumns);
  if (!base) return;
  // At least one output column per order; reject huge order before this loop.
  check(modelColumns + order);
  let expansion = 1;
  for (let power = 1; power <= order; power++) {
    expansion = Math.round((expansion * (base + power - 1)) / power);
    check(expansion);
    modelColumns += Math.min(components, expansion);
    check(modelColumns);
  }
}

function expand(values: Float64Array, indices: number[], length: number) {
  const output = new Float64Array(length).fill(NaN);
  indices.forEach((index, row) => {
    output[index] = values[row];
  });
  return output;
}

/** Browser port of the pinned PLDCorrector numerical path. Does not mutate input arrays. */
export function extractPldFlux(
  observation: PldInput,
  pixels?: readonly number[],
  options: PldOptions = {},
): PldResult {
  const frames = observation.pixelFrames;
  if (!frames) throw new Error("PLD requires a target pixel file.");
  if (!frames.errors) throw new Error("PLD requires pixel flux uncertainties (FLUX_ERR).");
  const n = observation.time.length;
  if (frames.cadenceRows.length !== n)
    throw new Error("Pixel rows and observation times are not aligned.");
  const image = medianImage(frames, frames.cadenceRows);
  const aperture =
    pixels === undefined
      ? thresholdPldPixels(image, frames.width, frames.height)
      : parseMask(pixels, image, frames);
  if (!aperture.length) throw new Error("The PLD source aperture is empty.");
  const frameSize = frames.width * frames.height;
  const indices: number[] = [];
  const rawFlux: number[] = [];
  const rawErrors: number[] = [];
  // TargetPixelFile's boolean-selected pixel arrays are Fortran-strided: NumPy
  // accumulates aperture sums sequentially in their source float32 dtype.
  const roundFlux = frames.values instanceof Float32Array ? Math.fround : (value: number) => value;
  const roundError = frames.errors instanceof Float32Array ? Math.fround : (value: number) => value;
  frames.cadenceRows.forEach((row, index) => {
    // TargetPixelFile propagates NaN for an entirely zero frame, before the
    // PLDCorrector constructor removes that cadence from both curve and cube.
    const offset = row * frameSize;
    let allZero = true;
    for (let pixel = 0; pixel < frameSize; pixel++) {
      if (frames.values[offset + pixel] !== 0) {
        allZero = false;
        break;
      }
    }
    if (allZero) return;
    let sum = 0,
      variance = 0,
      finiteFlux = false,
      finiteError = false;
    for (const pixel of aperture) {
      const value = frames.values[row * frameSize + pixel];
      const error = frames.errors![row * frameSize + pixel];
      if (!Number.isNaN(value)) {
        sum = roundFlux(sum + value);
        finiteFlux ||= Number.isFinite(value);
      }
      if (!Number.isNaN(error)) {
        variance = roundError(variance + roundError(error * error));
        finiteError ||= Number.isFinite(error);
      }
    }
    if (!finiteFlux || !finiteError || Number.isNaN(sum) || Number.isNaN(variance)) return;
    if (!Number.isFinite(sum) || !Number.isFinite(variance) || variance <= 0)
      throw new Error("PLD requires finite flux and positive aperture uncertainties.");
    if (!Number.isFinite(observation.time[index]))
      throw new Error("PLD requires finite observation times.");
    indices.push(index);
    rawFlux.push(sum);
    rawErrors.push(roundError(Math.sqrt(variance)));
  });
  if (!indices.length) throw new Error("PLD has no cadences with valid flux and uncertainties.");
  const flux = Float64Array.from(rawFlux);
  const errors = Float64Array.from(rawErrors);
  const time = Float64Array.from(indices, (i) => observation.time[i]);
  const rows = Uint32Array.from(indices, (i) => frames.cadenceRows[i]);
  const retainedImage = medianImage(frames, rows);
  const isK2 = observation.mission === "K2";
  const order = options.pld_order ?? (isK2 ? 3 : 1);
  const components = options.pca_components ?? (isK2 ? 16 : 3);
  const degree = options.spline_degree ?? 5;
  const knots = options.spline_n_knots ?? Math.floor(indices.length / 50);
  const iterations = options.niters ?? 5;
  const sigma = options.sigma ?? 5;
  if (
    !Number.isInteger(order) ||
    order < 1 ||
    !Number.isInteger(components) ||
    components < 1 ||
    !Number.isInteger(degree) ||
    degree < 0 ||
    !Number.isInteger(iterations) ||
    iterations < 1 ||
    !(sigma > 0)
  )
    throw new Error("PLD order, PCA, spline, clipping, or iteration settings are invalid.");
  const pldPixels = parseMask(
    options.pld_aperture_mask ?? (isK2 ? "threshold" : "empty"),
    retainedImage,
    frames,
  );
  const backgroundPixels = parseMask(
    options.background_aperture_mask === undefined
      ? "background"
      : options.background_aperture_mask,
    retainedImage,
    frames,
  );
  preflightDesign(rows.length, knots, order, components, pldPixels.length, backgroundPixels.length);
  const normalizeBackground = options.normalize_background_pixels ?? isK2;
  const warnings: string[] = [];
  const warn = (message: string) => {
    if (!warnings.includes(message)) warnings.push(message);
  };
  const pcaRandom = numpyUniformRandom(options.random_seed ?? 42);
  const backgroundDivisor = normalizeBackground
    ? Float64Array.from(rows, (row) =>
        backgroundPixels.reduce((sum, pixel) => {
          const value = frames.values[row * frameSize + pixel];
          return roundFlux(sum + (Number.isNaN(value) ? 0 : value));
        }, 0),
      )
    : undefined;
  const background = principalComponents(
    readRegressors(frames, rows, backgroundPixels, backgroundDivisor),
    components,
    rows.length,
    warn,
    frames.values instanceof Float32Array,
    pcaRandom,
  );
  options.pca_trace?.("background", background);
  const spline = (options.sparse ? sparseSplineColumns : splineColumns)(time, knots, degree);
  const priorSigma =
    frames.values instanceof Float32Array
      ? Math.fround(float32PopulationStd(flux) * 10)
      : populationStd(flux) * 10;
  if (!(priorSigma > 0) || !Number.isFinite(priorSigma))
    throw new Error("PLD needs nonzero finite flux variation to define its coefficient priors.");
  const pixelColumns: Float64Array[] = [];
  const priors: number[] = [];
  if (pldPixels.length) {
    const raw = readRegressors(frames, rows, pldPixels, flux);
    const base =
      components > 0
        ? principalComponents(
            raw,
            components,
            rows.length,
            warn,
            frames.values instanceof Float32Array,
            pcaRandom,
          )
        : raw;
    options.pca_trace?.("pixel-input", base);
    for (let power = 1; power <= order; power++) {
      const expanded = products(base, power, rows.length);
      const reduced =
        components > 0
          ? principalComponents(expanded, components, rows.length, warn, false, pcaRandom, true)
          : expanded;
      options.pca_trace?.(`pixel-order-${power}`, reduced);
      pixelColumns.push(...reduced);
      priors.push(
        ...reduced.map(() => priorSigma / (components > 0 ? components : expanded.length)),
      );
    }
  }
  const columns = [...pixelColumns, ...background, ...spline];
  if (columns.length > 2048) throw new Error("PLD fit exceeds the browser's 2,048-column limit.");
  priors.push(...background.map(() => priorSigma), ...spline.map(() => priorSigma));
  if (options.cadence_mask && options.cadence_mask.length !== n)
    throw new Error("PLD cadence_mask must match observation.time length.");
  const cadenceMask = indices.map((i) =>
    options.cadence_mask ? Boolean(options.cadence_mask[i]) : true,
  );
  let outliers = cadenceMask.map(() => false);
  let coefficients: number[] = [];
  let fit: ReturnType<typeof fitCoefficients> | undefined;
  // In the reference's current Astropy runtime, Quantity(np.ma.masked_array)
  // strips the model mask before sigma_clip. Fitting excludes masked cadences,
  // while clipping statistics are recomputed over *all* residuals each pass.
  // Excluding prior outliers here can change later fits by hundreds of e-/s.
  const clippingSample = new Array<boolean>(rows.length).fill(true);
  for (let iteration = 0; iteration < iterations; iteration++) {
    const fitMask = cadenceMask.map((on, i) => on && !outliers[i]);
    if (!fitMask.some(Boolean)) throw new Error("No cadences remain in the PLD fit.");
    fit = fitCoefficients(
      columns,
      flux,
      errors,
      fitMask,
      priors,
      frames.values instanceof Float32Array,
      frames.errors instanceof Float32Array,
      options.sparse ?? false,
    );
    coefficients = fit.coefficients;
    const model = multiplyColumns(columns, coefficients, rows.length, options.sparse ?? false);
    const residuals = Float64Array.from(flux, (value, i) => value - model[i]);
    const clipped = sigmaClip(residuals, clippingSample, sigma);
    outliers = outliers.map((on, i) => on || clipped[i]);
  }
  const rawModel = multiplyColumns(columns, coefficients, rows.length, options.sparse ?? false);
  const modelMedian = median(rawModel);
  const model = Float64Array.from(rawModel, (value) => value - modelMedian);
  const pixelModel = multiplyColumns(
    pixelColumns,
    coefficients.slice(0, pixelColumns.length),
    rows.length,
    options.sparse ?? false,
  );
  const backgroundModel = multiplyColumns(
    background,
    coefficients.slice(pixelColumns.length, pixelColumns.length + background.length),
    rows.length,
    options.sparse ?? false,
  );
  const splineModel = multiplyColumns(
    spline,
    coefficients.slice(pixelColumns.length + background.length),
    rows.length,
    options.sparse ?? false,
    true,
  );
  const trendMedian = median(splineModel);
  const corrected = Float64Array.from(
    flux,
    (value, i) =>
      value - model[i] + ((options.restore_trend ?? true) ? splineModel[i] - trendMedian : 0),
  );
  const modelError = options.propagate_errors
    ? modelUncertainty(
        columns,
        coefficients,
        fit!.cholesky,
        rows.length,
        options.random_seed,
        fit!.precision,
        options.sparse ?? false,
      )
    : new Float64Array(rows.length);
  // RegressionCorrector squares the source uncertainties before adding its
  // float64 model variance. Preserve that first operation's native dtype;
  // hypot(value, 0) would silently skip the float32 variance rounding.
  const correctedErrors = Float64Array.from(errors, (value, i) =>
    Math.sqrt(roundError(value * value) + modelError[i] * modelError[i]),
  );
  const fitMask = Array<boolean>(n).fill(false);
  indices.forEach((index, row) => {
    fitMask[index] = cadenceMask[row] && !outliers[row];
  });
  return {
    flux: expand(corrected, indices, n),
    fluxError: expand(correctedErrors, indices, n),
    diagnostics: {
      method: "pld",
      reference,
      weighting: "weighted",
      order,
      components,
      fitCadences: fitMask.filter(Boolean).length,
      excludedCadences: n - fitMask.filter(Boolean).length,
      qualityPolicy: "input-cadences",
      iterations,
      warnings,
      aperturePixels: aperture,
      pldPixels,
      backgroundPixels,
      retainedCadenceIndices: indices,
      model: expand(model, indices, n),
      modelError: expand(modelError, indices, n),
      pixelModel: expand(pixelModel, indices, n),
      backgroundModel: expand(backgroundModel, indices, n),
      splineModel: expand(splineModel, indices, n),
      fitMask,
    },
  };
}
