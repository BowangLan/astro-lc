/*! Cotrending Basis Vectors (CBV) corrector adapted from Lightkurve,
 * Copyright (c) 2018-2021 The Authors. MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * CBVCorrector & CotrendingBasisVectors:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/cbvcorrector.py
 * Goodness metrics:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/metrics.py
 * RegressionCorrector:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
 */
import type {
  CbvIndicesSpec,
  CbvInput,
  CbvOptions,
  CbvResult,
  CbvSet,
  CbvSolverMode,
  CbvTypeName,
} from "./cbv-types";
import {
  alignCbvSet,
  brentMinimizeBounded,
  createPrng,
  fitElasticNet,
  fitGaussianPriorRegression,
  interpolateCbvSet,
  median,
  multiplyDesignColumns,
  overfitMetricLombScargle,
  underfitMetricNeighbors,
} from "./cbv-numerics";

const REFERENCE = "lightkurve/CBVCorrector@f762d52b09f0e928b691e4a5700dcb849fcbcb27";

const DEFAULT_CBV_TYPE: readonly CbvTypeName[] = ["SingleScale"];
const DEFAULT_CBV_INDICES: readonly CbvIndicesSpec[] = [[1, 2, 3, 4, 5, 6, 7, 8]];
const DEFAULT_ALPHA_BOUNDS: readonly [number, number] = [1e-4, 1e4];

const COMPATIBLE_FLUX_UNITS = new Set([
  "e-/s",
  "e- / s",
  "e- s-1",
  "e- s^-1",
  "e-/sec",
  "e- / sec",
  "e-/second",
  "e- / second",
  "electron/s",
  "electron / s",
  "electron/sec",
  "electron / sec",
  "electron/second",
  "electron / second",
  "electrons/s",
  "electrons / s",
  "electrons/sec",
  "electrons / sec",
  "electrons/second",
  "electrons / second",
  "electron s-1",
  "electron s^-1",
  "electrons s-1",
  "electrons s^-1",
]);

function validateFluxUnit(unit: string | null | undefined): void {
  if (unit === undefined || unit === null) return;
  const normalized = unit.trim().toLowerCase().replace(/\s+/g, " ");
  if (!COMPATIBLE_FLUX_UNITS.has(normalized)) {
    throw new Error(
      `CBVCorrector expects light curve to be passed in e-/s units (received "${unit}").`,
    );
  }
}

function expandArray(
  values: Float64Array,
  indices: readonly number[],
  length: number,
): Float64Array {
  const out = new Float64Array(length).fill(NaN);
  for (let row = 0; row < indices.length; row++) {
    out[indices[row]] = values[row];
  }
  return out;
}

function selectByMask(values: Float64Array, mask: readonly boolean[]): Float64Array {
  let count = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) count++;
  const out = new Float64Array(count);
  let cursor = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i]) out[cursor++] = values[i];
  }
  return out;
}

function availableVectorKeys(cbvSet: CbvSet): number[] {
  return Object.keys(cbvSet.vectors)
    .map(Number)
    .filter((k) => Number.isInteger(k) && k >= 1)
    .sort((a, b) => a - b);
}

function matchCbvSet(cbvSets: readonly CbvSet[], requestedType: CbvTypeName): CbvSet[] {
  if (requestedType.startsWith("MultiScale")) {
    const band = Number(requestedType.slice("MultiScale".length));
    if (!Number.isInteger(band) || band < 1) {
      throw new Error(`Invalid MultiScale CBV type "${requestedType}".`);
    }
    return cbvSets.filter((set) => set.cbvType === "MultiScale" && set.band === band);
  }
  return cbvSets.filter((set) => set.cbvType === requestedType);
}

function extractExtraDesignMatrix(
  extDm: readonly (readonly number[])[],
  totalCadences: number,
  retainedIndices: readonly number[],
): Float64Array[] {
  const rowCount = extDm.length;
  if (rowCount !== totalCadences && rowCount !== retainedIndices.length) {
    throw new Error("ext_dm must contain the same number of cadences as flux.");
  }
  const colCount = extDm[0]?.length ?? 0;
  if (colCount === 0) {
    throw new Error("ext_dm must contain at least one regressor column.");
  }
  for (let r = 0; r < rowCount; r++) {
    if (extDm[r].length !== colCount) {
      throw new Error("ext_dm rows must all have the same number of columns.");
    }
  }

  const useRetainedIndexing = rowCount === totalCadences;
  const cols: Float64Array[] = [];
  for (let c = 0; c < colCount; c++) {
    const col = new Float64Array(retainedIndices.length);
    for (let r = 0; r < retainedIndices.length; r++) {
      const sourceRow = useRetainedIndexing ? retainedIndices[r] : r;
      col[r] = extDm[sourceRow][c];
    }
    cols.push(col);
  }
  return cols;
}

/**
 * Browser/TypeScript port of Lightkurve's CBVCorrector.
 * Supports goodness-metric-optimized L2 regularization ("correct"), fixed Gaussian prior
 * ridge regression ("gaussian_prior"), and L1/L2 ElasticNet ("elasticnet").
 * Does not mutate input arrays.
 */
export function correctCbvLightCurve(input: CbvInput, options: CbvOptions = {}): CbvResult {
  const totalCadences = input.time.length;
  if (totalCadences === 0) {
    throw new Error("CBVCorrector requires a non-empty light curve.");
  }
  if (input.flux.length !== totalCadences) {
    throw new Error("CBVCorrector requires time and flux arrays to have the same length.");
  }
  if (input.fluxError != null && input.fluxError.length !== totalCadences) {
    throw new Error("CBVCorrector requires fluxError to have the same length as flux.");
  }
  if (input.cadenceno != null && input.cadenceno.length !== totalCadences) {
    throw new Error("CBVCorrector requires cadenceno to have the same length as time.");
  }
  if (options.cadence_mask != null && options.cadence_mask.length !== totalCadences) {
    throw new Error("CBV cadence_mask must match input.time length.");
  }
  if (input.neighborFluxes != null) {
    for (let j = 0; j < input.neighborFluxes.length; j++) {
      if (input.neighborFluxes[j].length !== totalCadences) {
        throw new Error("Each neighboring target flux array must match input.time length.");
      }
    }
  }

  validateFluxUnit(input.unit);

  const interpolateCbvs = options.interpolate_cbvs ?? false;
  const extrapolateCbvs = options.extrapolate_cbvs ?? false;
  if (extrapolateCbvs && !interpolateCbvs) {
    throw new Error("interpolate_cbvs must be True if extrapolate_cbvs is True.");
  }

  const solver: CbvSolverMode = options.solver ?? "correct";
  if (solver !== "correct" && solver !== "gaussian_prior" && solver !== "elasticnet") {
    throw new Error(`Unsupported CBV solver "${String(solver)}".`);
  }

  const cbvType = options.cbv_type === undefined ? DEFAULT_CBV_TYPE : options.cbv_type;
  const cbvIndices = options.cbv_indices === undefined ? DEFAULT_CBV_INDICES : options.cbv_indices;

  if ((cbvType === null) !== (cbvIndices === null)) {
    throw new Error("Both cbv_type and cbv_indices must be null, or neither.");
  }

  const useCbvs = cbvType !== null && cbvIndices !== null;
  if (!useCbvs && options.ext_dm == null) {
    throw new Error("Either CBVs or ext_dm must be provided.");
  }

  const normalizedMission = input.mission?.trim().toLowerCase() ?? null;
  if (useCbvs) {
    if (!Array.isArray(cbvType) || !Array.isArray(cbvIndices)) {
      throw new Error("cbv_type and cbv_indices must be arrays.");
    }
    if (cbvType.length === 0) {
      throw new Error("cbv_type must contain at least one CBV type.");
    }
    if (cbvType.length !== cbvIndices.length) {
      throw new Error("cbv_type and cbv_indices must be the same length.");
    }
    if (normalizedMission === "kepler" || normalizedMission === "k2") {
      if (cbvType.length !== 1 || cbvType[0] !== "SingleScale") {
        throw new Error("cbv_type must be only SingleScale for Kepler and K2 missions.");
      }
    }
    if (cbvType.length > 1 && normalizedMission !== "tess") {
      throw new Error("Multiple CBV types are only allowed for TESS.");
    }
    for (const spec of cbvIndices) {
      if (spec === "ALL") continue;
      if (!Array.isArray(spec)) {
        throw new Error('cbv_indices entries must be an array of 1-based integers or "ALL".');
      }
      for (const idx of spec) {
        if (idx === 0) {
          throw new Error("CBVs use 1-based indexing. Do not request CBV index '0'.");
        }
        if (!Number.isInteger(idx) || idx < 1) {
          throw new Error(
            `Invalid CBV vector index ${String(idx)}; indices must be 1-based positive integers.`,
          );
        }
      }
    }
  }

  // Filter NaN / non-finite cadences (matching lc.remove_nans() + RegressionCorrector.__init__)
  let hasFiniteErrors = false;
  if (input.fluxError != null) {
    for (let i = 0; i < totalCadences; i++) {
      if (Number.isFinite(input.fluxError[i])) {
        hasFiniteErrors = true;
        break;
      }
    }
  }

  const retainedIndices: number[] = [];
  for (let i = 0; i < totalCadences; i++) {
    if (!Number.isFinite(input.time[i]) || !Number.isFinite(input.flux[i])) continue;
    if (hasFiniteErrors) {
      const err = input.fluxError![i];
      if (!Number.isFinite(err)) continue;
      if (err <= 0) {
        throw new Error(
          "Input light curve contains flux uncertainties smaller than or equal to zero.",
        );
      }
    }
    retainedIndices.push(i);
  }

  const retainedLen = retainedIndices.length;
  if (retainedLen === 0) {
    throw new Error("CBVCorrector has no cadences with finite time and flux.");
  }

  const retainedTime = Float64Array.from(retainedIndices, (i) => input.time[i]);
  const retainedFlux = Float64Array.from(retainedIndices, (i) => input.flux[i]);
  const retainedFluxErr = hasFiniteErrors
    ? Float64Array.from(retainedIndices, (i) => input.fluxError![i])
    : new Float64Array(retainedLen).fill(1);
  const retainedCadenceno =
    input.cadenceno != null ? Float64Array.from(retainedIndices, (i) => input.cadenceno![i]) : null;
  const retainedCadenceMask = retainedIndices.map((i) =>
    options.cadence_mask != null ? Boolean(options.cadence_mask[i]) : true,
  );
  const retainedNeighbors =
    input.neighborFluxes != null && input.neighborFluxes.length > 0
      ? input.neighborFluxes.map((arr) => Float64Array.from(retainedIndices, (i) => arr[i]))
      : null;

  const warnings: string[] = [];
  const warn = (message: string) => {
    if (!warnings.includes(message)) warnings.push(message);
  };

  // Align or interpolate CBVs onto the retained light curve cadences
  const columns: Float64Array[] = [];
  const cbvTypesUsed: string[] = [];

  if (useCbvs) {
    if (!interpolateCbvs && retainedCadenceno === null) {
      throw new Error(
        "Aligning CBVs requires cadence numbers (cadenceno), or set interpolate_cbvs: true.",
      );
    }

    const syncedCbvs = input.cbvs.map((cbvSet) =>
      interpolateCbvs
        ? interpolateCbvSet(cbvSet, retainedTime, extrapolateCbvs, retainedCadenceno, warn)
        : alignCbvSet(cbvSet, retainedCadenceno!, warn),
    );

    for (let k = 0; k < cbvType.length; k++) {
      const requestedType = cbvType[k];
      const requestedSpec = cbvIndices[k];
      const matchedSets = matchCbvSet(syncedCbvs, requestedType);

      for (const matchedSet of matchedSets) {
        const availableKeys = availableVectorKeys(matchedSet);
        const availableSet = new Set(availableKeys);
        const selectedKeys: number[] =
          requestedSpec === "ALL"
            ? availableKeys
            : requestedSpec.filter((idx: number) => availableSet.has(idx));

        if (selectedKeys.length > 0) {
          cbvTypesUsed.push(requestedType);
          for (const key of selectedKeys) {
            columns.push(matchedSet.vectors[key]);
          }
        }
      }
    }
  }

  if (options.ext_dm != null) {
    const extraCols = extractExtraDesignMatrix(options.ext_dm, totalCadences, retainedIndices);
    columns.push(...extraCols);
  }

  const vectorCount = columns.length;
  if (vectorCount === 0) {
    throw new Error("No matching CBV vectors or extra design matrix columns were found.");
  }

  // Trailing Constant column (required by both Gaussian prior and ElasticNet solvers)
  columns.push(new Float64Array(retainedLen).fill(1));

  // Execute selected solver
  let finalAlpha: number;
  let finalModel: Float64Array;
  let finalModelError: Float64Array;
  let finalCoefficients: Float64Array;
  let finalFitMask: boolean[];
  let overFittingScore: number | null = null;
  let underFittingScore: number | null = null;

  if (solver === "gaussian_prior") {
    const alpha = options.alpha ?? 1e-20;
    const sigma = options.sigma ?? 5;
    const niters = options.niters ?? 5;
    const propagateErrors = options.propagate_errors ?? false;
    if (!Number.isFinite(alpha) || alpha < 0) {
      throw new Error("alpha must be a non-negative finite number.");
    }
    if (!Number.isFinite(sigma) || sigma <= 0) {
      throw new Error("sigma must be a positive finite number.");
    }
    if (!Number.isInteger(niters) || niters < 1) {
      throw new Error("niters must be an integer >= 1.");
    }

    const fit = fitGaussianPriorRegression(
      columns,
      retainedFlux,
      retainedFluxErr,
      retainedCadenceMask,
      alpha,
      sigma,
      niters,
      propagateErrors,
      options.random_seed,
    );
    finalAlpha = alpha;
    finalModel = fit.model;
    finalModelError = fit.modelError;
    finalCoefficients = fit.coefficients;
    finalFitMask = fit.fitMask;
  } else if (solver === "elasticnet") {
    const alpha = options.alpha ?? 1e-20;
    const l1Ratio = options.l1_ratio ?? 0.01;
    const maxIter = options.max_iter ?? 1000;
    const tol = options.tol ?? 1e-4;
    if (!Number.isInteger(maxIter) || maxIter < 1) {
      throw new Error("max_iter must be an integer >= 1.");
    }

    const validRows = new Array<boolean>(retainedLen);
    for (let r = 0; r < retainedLen; r++) {
      let ok = Number.isFinite(retainedFlux[r]);
      if (ok) {
        for (let c = 0; c < columns.length; c++) {
          if (!Number.isFinite(columns[c][r])) {
            ok = false;
            break;
          }
        }
      }
      validRows[r] = ok;
    }

    const fitMask = validRows.map((ok, r) => ok && retainedCadenceMask[r]);
    const coefficients = fitElasticNet(
      columns,
      retainedFlux,
      alpha,
      l1Ratio,
      maxIter,
      tol,
      fitMask,
    );

    // Exclude trailing Constant column when forming model_flux (cbvcorrector.py lines 377-379)
    const nonConstCols = columns.slice(0, -1);
    const nonConstCoeffs = coefficients.subarray(0, coefficients.length - 1);
    const rawModel = multiplyDesignColumns(nonConstCols, nonConstCoeffs, retainedLen, validRows);
    const modelMed = median(rawModel);
    const model = new Float64Array(retainedLen);
    for (let r = 0; r < retainedLen; r++) {
      model[r] = validRows[r] ? rawModel[r] - modelMed : NaN;
    }

    finalAlpha = alpha;
    finalModel = model;
    finalModelError = Float64Array.from(validRows, (ok) => (ok ? 0 : NaN));
    finalCoefficients = coefficients;
    finalFitMask = fitMask;
  } else {
    // solver === "correct": optimize alpha via bounded Brent's method on goodness metrics
    const alphaBounds = options.alpha_bounds ?? DEFAULT_ALPHA_BOUNDS;
    const targetOverScore = options.target_over_score ?? 0.5;
    const targetUnderScore = options.target_under_score ?? 0.5;
    const maxIter = options.max_iter ?? 100;
    const sigma = options.sigma ?? 5;
    const niters = options.niters ?? 5;
    const propagateErrors = options.propagate_errors ?? false;

    if (
      alphaBounds.length !== 2 ||
      !Number.isFinite(alphaBounds[0]) ||
      !Number.isFinite(alphaBounds[1]) ||
      alphaBounds[0] < 0 ||
      alphaBounds[0] > alphaBounds[1]
    ) {
      throw new Error("alpha_bounds must be [lower, upper] with 0 <= lower <= upper.");
    }
    if (!Number.isInteger(maxIter) || maxIter < 1) {
      throw new Error("max_iter must be an integer >= 1.");
    }
    if (!Number.isFinite(sigma) || sigma <= 0) {
      throw new Error("sigma must be a positive finite number.");
    }
    if (!Number.isInteger(niters) || niters < 1) {
      throw new Error("niters must be an integer >= 1.");
    }

    const canComputeUnder = retainedNeighbors !== null && retainedNeighbors.length > 0;
    if (targetUnderScore > 0 && !canComputeUnder) {
      warn(
        "No neighboring target fluxes provided; under-fitting metric skipped during alpha optimization (optimizing with over-fitting metric only).",
      );
    }

    const maskedTime = selectByMask(retainedTime, retainedCadenceMask);
    const maskedOrigFlux = selectByMask(retainedFlux, retainedCadenceMask);
    const maskedErr = selectByMask(retainedFluxErr, retainedCadenceMask);
    const maskedNeighbors = canComputeUnder
      ? retainedNeighbors.map((arr) => selectByMask(arr, retainedCadenceMask))
      : null;

    const overRng = createPrng(options.random_seed);
    const leakFactor = 0.01;

    const objective = (alpha: number): number => {
      const fit = fitGaussianPriorRegression(
        columns,
        retainedFlux,
        retainedFluxErr,
        retainedCadenceMask,
        alpha,
        sigma,
        niters,
        false,
      );
      const corrFlux = new Float64Array(retainedLen);
      for (let r = 0; r < retainedLen; r++) corrFlux[r] = retainedFlux[r] - fit.model[r];
      const maskedCorrFlux = selectByMask(corrFlux, retainedCadenceMask);

      let overMetric =
        targetOverScore > 0
          ? overfitMetricLombScargle(
              maskedTime,
              maskedOrigFlux,
              maskedCorrFlux,
              maskedErr,
              1,
              overRng,
            )
          : 1;

      let underMetric =
        targetUnderScore > 0 && maskedNeighbors !== null
          ? underfitMetricNeighbors(maskedCorrFlux, maskedNeighbors)
          : 1;

      if (targetOverScore > 0 && overMetric >= targetOverScore) {
        overMetric = targetOverScore + leakFactor * (overMetric - targetOverScore);
      }
      if (targetUnderScore > 0 && maskedNeighbors !== null && underMetric >= targetUnderScore) {
        underMetric = targetUnderScore + leakFactor * (underMetric - targetUnderScore);
      }

      return -(overMetric + underMetric);
    };

    const optResult = brentMinimizeBounded(objective, alphaBounds[0], alphaBounds[1], maxIter);
    const bestAlpha = optResult.x;

    // Re-fit at the optimized alpha (scipy.optimize.minimize_scalar does not exit on the best x)
    const finalFit = fitGaussianPriorRegression(
      columns,
      retainedFlux,
      retainedFluxErr,
      retainedCadenceMask,
      bestAlpha,
      sigma,
      niters,
      propagateErrors,
      options.random_seed,
    );

    const finalCorrFlux = new Float64Array(retainedLen);
    const finalCorrErr = new Float64Array(retainedLen);
    for (let r = 0; r < retainedLen; r++) {
      finalCorrFlux[r] = retainedFlux[r] - finalFit.model[r];
      finalCorrErr[r] = Math.hypot(retainedFluxErr[r], finalFit.modelError[r]);
    }
    const maskedFinalCorrFlux = selectByMask(finalCorrFlux, retainedCadenceMask);
    const maskedFinalCorrErr = selectByMask(finalCorrErr, retainedCadenceMask);

    if (targetOverScore > 0) {
      overFittingScore = overfitMetricLombScargle(
        maskedTime,
        maskedOrigFlux,
        maskedFinalCorrFlux,
        maskedFinalCorrErr,
        10,
        overRng,
      );
    }
    if (targetUnderScore > 0 && maskedNeighbors !== null) {
      underFittingScore = underfitMetricNeighbors(maskedFinalCorrFlux, maskedNeighbors);
    }

    finalAlpha = bestAlpha;
    finalModel = finalFit.model;
    finalModelError = finalFit.modelError;
    finalCoefficients = finalFit.coefficients;
    finalFitMask = finalFit.fitMask;
  }

  const correctedRetained = new Float64Array(retainedLen);
  const correctedErrRetained = new Float64Array(retainedLen);
  for (let r = 0; r < retainedLen; r++) {
    correctedRetained[r] = retainedFlux[r] - finalModel[r];
    correctedErrRetained[r] = Math.hypot(retainedFluxErr[r], finalModelError[r]);
  }

  const fullFitMask = new Array<boolean>(totalCadences).fill(false);
  for (let r = 0; r < retainedLen; r++) {
    fullFitMask[retainedIndices[r]] = finalFitMask[r];
  }
  const fitCadences = fullFitMask.filter(Boolean).length;

  return {
    flux: expandArray(correctedRetained, retainedIndices, totalCadences),
    fluxError: expandArray(correctedErrRetained, retainedIndices, totalCadences),
    diagnostics: {
      method: "cbv",
      solver,
      reference: REFERENCE,
      alpha: finalAlpha,
      overFittingScore,
      underFittingScore,
      cbvTypesUsed,
      vectorCount,
      interpolated: interpolateCbvs,
      extrapolated: extrapolateCbvs,
      retainedCadenceIndices: retainedIndices,
      fitCadences,
      excludedCadences: totalCadences - fitCadences,
      model: expandArray(finalModel, retainedIndices, totalCadences),
      fitMask: fullFitMask,
      coefficients: finalCoefficients,
      warnings,
    },
  };
}
