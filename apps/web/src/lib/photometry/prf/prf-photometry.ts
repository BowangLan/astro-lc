/*! Kepler TPFModel, PRFPhotometry, and extractPrfLightCurve adapted from Lightkurve,
 * Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * TPFModel & PRFPhotometry:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/tpfmodel.py
 * KeplerTargetPixelFile.get_model / extract_prf_photometry / prf_lightcurve:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 */
import {
  evaluatePrior,
  gaussianNegativeLogLikelihood,
  isFixedPrior,
  minimizeNelderMead,
  minimizePowell,
  poissonNegativeLogLikelihood,
  priorMean,
  priorStepScale,
} from "./prf-optimizer";
import { channelToModuleOutput, createKeplerPrfModel, KeplerPrfModel } from "./prf-spline";
import type {
  PrfBackgroundPrior,
  PrfDiagnostics,
  PrfFocusPrior,
  PrfInput,
  PrfLossFunction,
  PrfMotionPrior,
  PrfOptimizerMethod,
  PrfOptions,
  PrfPixelFrames,
  PrfPriorSpec,
  PrfResult,
  PrfStarParameters,
  PrfStarPrior,
  TpfFitResult,
  TpfModelParameters,
} from "./prf-types";

const PRF_REFERENCE = "lightkurve/prf@f762d52b09f0e928b691e4a5700dcb849fcbcb27";
const EXPERIMENTAL_WARNING = "PRF-fitting photometry is experimental in Lightkurve.";

export function defaultBackgroundPrior(): PrfBackgroundPrior {
  return { flux: { kind: "fixed", value: 0 } };
}

export function defaultFocusPrior(): PrfFocusPrior {
  return {
    scale_col: { kind: "gaussian", mean: 1, variance: 0.0001 },
    scale_row: { kind: "gaussian", mean: 1, variance: 0.0001 },
    rotation_angle: { kind: "uniform", lower: -3.1415, upper: 3.1415 },
  };
}

export function defaultMotionPrior(): PrfMotionPrior {
  return {
    shift_col: { kind: "gaussian", mean: 0, variance: 1.0 },
    shift_row: { kind: "gaussian", mean: 0, variance: 1.0 },
  };
}

export interface TpfModelInit {
  starPriors: readonly PrfStarPrior[];
  backgroundPrior?: PrfBackgroundPrior;
  focusPrior?: PrfFocusPrior;
  motionPrior?: PrfMotionPrior;
  prfModel: KeplerPrfModel;
  fitBackground?: boolean;
  fitFocus?: boolean;
  fitMotion?: boolean;
}

export interface TpfFitOptions {
  lossFunction?: PrfLossFunction;
  optimizerMethod?: PrfOptimizerMethod;
  errors?: ArrayLike<number> | null;
  posCorr1?: number | null;
  posCorr2?: number | null;
  maxIter?: number;
  tol?: number;
  warmStart?: Float64Array | null;
}

type ParamSlot =
  | { group: "star"; starIndex: number; field: "col" | "row" | "flux"; prior: PrfPriorSpec }
  | { group: "background"; field: "flux"; prior: PrfPriorSpec }
  | {
      group: "focus";
      field: "scale_col" | "scale_row" | "rotation_angle";
      prior: PrfPriorSpec;
    }
  | { group: "motion"; field: "shift_col" | "shift_row"; prior: PrfPriorSpec };

function applyPosCorrToPrior(
  prior: PrfPriorSpec,
  posCorr: number | null | undefined,
): PrfPriorSpec {
  if (posCorr == null || !Number.isFinite(posCorr) || Math.abs(posCorr) >= 50) {
    return prior;
  }
  switch (prior.kind) {
    case "gaussian":
      return { kind: "gaussian", mean: posCorr, variance: prior.variance };
    case "fixed":
      return { kind: "fixed", value: posCorr };
    case "uniform": {
      const halfSpan = 0.5 * (prior.upper - prior.lower);
      return { kind: "uniform", lower: posCorr - halfSpan, upper: posCorr + halfSpan };
    }
  }
}

/**
 * Port of `lightkurve.prf.TPFModel`: models a single-cadence Kepler/K2 target pixel image
 * as a sum of calibrated PRFs plus uniform background, optional focus stretch/rotation,
 * and optional pointing shifts.
 */
export class TpfModel {
  readonly starPriors: readonly PrfStarPrior[];
  readonly backgroundPrior: PrfBackgroundPrior;
  readonly focusPrior: PrfFocusPrior;
  readonly motionPrior: PrfMotionPrior;
  readonly prfModel: KeplerPrfModel;
  readonly fitBackground: boolean;
  readonly fitFocus: boolean;
  readonly fitMotion: boolean;

  constructor(init: TpfModelInit) {
    this.starPriors = init.starPriors;
    this.backgroundPrior = init.backgroundPrior ?? defaultBackgroundPrior();
    this.focusPrior = init.focusPrior ?? defaultFocusPrior();
    this.motionPrior = init.motionPrior ?? defaultMotionPrior();
    this.prfModel = init.prfModel;
    this.fitBackground = init.fitBackground ?? true;
    this.fitFocus = init.fitFocus ?? false;
    this.fitMotion = init.fitMotion ?? false;
  }

  private resolveMotionPrior(posCorr1?: number | null, posCorr2?: number | null): PrfMotionPrior {
    return {
      shift_col: applyPosCorrToPrior(this.motionPrior.shift_col, posCorr1),
      shift_row: applyPosCorrToPrior(this.motionPrior.shift_row, posCorr2),
    };
  }

  /** Returns initial parameter guesses from the prior means (with optional pos_corr update). */
  getInitialGuesses(posCorr1?: number | null, posCorr2?: number | null): TpfModelParameters {
    const motionPrior = this.resolveMotionPrior(posCorr1, posCorr2);
    const stars: PrfStarParameters[] = this.starPriors.map((sp) => ({
      col: priorMean(sp.col),
      row: priorMean(sp.row),
      flux: priorMean(sp.flux),
      targetId: sp.targetId ?? null,
    }));
    return {
      stars,
      background: {
        flux: priorMean(this.backgroundPrior.flux),
        fitted: this.fitBackground,
      },
      focus: {
        scale_col: priorMean(this.focusPrior.scale_col),
        scale_row: priorMean(this.focusPrior.scale_row),
        rotation_angle: priorMean(this.focusPrior.rotation_angle),
        fitted: this.fitFocus,
      },
      motion: {
        shift_col: priorMean(motionPrior.shift_col),
        shift_row: priorMean(motionPrior.shift_row),
        fitted: this.fitMotion,
      },
    };
  }

  /** Predicts the 2D target pixel image (flattened row-major) for a given parameter set. */
  predict(params?: TpfModelParameters, out?: Float64Array): Float64Array {
    const resolved = params ?? this.getInitialGuesses();
    const [rowdim, coldim] = this.prfModel.shape;
    const image = out ?? new Float64Array(rowdim * coldim);
    image.fill(resolved.background.flux);
    for (let i = 0; i < resolved.stars.length; i++) {
      const star = resolved.stars[i];
      this.prfModel.evaluateAdd(
        star.col + resolved.motion.shift_col,
        star.row + resolved.motion.shift_row,
        star.flux,
        resolved.focus.scale_col,
        resolved.focus.scale_row,
        resolved.focus.rotation_angle,
        image,
      );
    }
    return image;
  }

  /** Evaluates the negative log prior probability for the model parameters. */
  logpPrior(params: TpfModelParameters, motionPriorOverride?: PrfMotionPrior): number {
    let logp = 0;
    for (let i = 0; i < this.starPriors.length; i++) {
      const sp = this.starPriors[i];
      const star = params.stars[i];
      logp += evaluatePrior(sp.col, star.col);
      if (!Number.isFinite(logp)) return Infinity;
      logp += evaluatePrior(sp.row, star.row);
      if (!Number.isFinite(logp)) return Infinity;
      logp += evaluatePrior(sp.flux, star.flux);
      if (!Number.isFinite(logp)) return Infinity;
    }
    if (this.fitBackground) {
      logp += evaluatePrior(this.backgroundPrior.flux, params.background.flux);
      if (!Number.isFinite(logp)) return Infinity;
    }
    if (this.fitFocus) {
      logp += evaluatePrior(this.focusPrior.scale_col, params.focus.scale_col);
      if (!Number.isFinite(logp)) return Infinity;
      logp += evaluatePrior(this.focusPrior.scale_row, params.focus.scale_row);
      if (!Number.isFinite(logp)) return Infinity;
      logp += evaluatePrior(this.focusPrior.rotation_angle, params.focus.rotation_angle);
      if (!Number.isFinite(logp)) return Infinity;
    }
    if (this.fitMotion) {
      const mp = motionPriorOverride ?? this.motionPrior;
      logp += evaluatePrior(mp.shift_col, params.motion.shift_col);
      if (!Number.isFinite(logp)) return Infinity;
      logp += evaluatePrior(mp.shift_row, params.motion.shift_row);
      if (!Number.isFinite(logp)) return Infinity;
    }
    return logp;
  }

  private buildFreeSlots(motionPrior: PrfMotionPrior): ParamSlot[] {
    const slots: ParamSlot[] = [];
    for (let i = 0; i < this.starPriors.length; i++) {
      const sp = this.starPriors[i];
      if (!isFixedPrior(sp.col))
        slots.push({ group: "star", starIndex: i, field: "col", prior: sp.col });
      if (!isFixedPrior(sp.row))
        slots.push({ group: "star", starIndex: i, field: "row", prior: sp.row });
      if (!isFixedPrior(sp.flux)) {
        slots.push({ group: "star", starIndex: i, field: "flux", prior: sp.flux });
      }
    }
    if (this.fitBackground && !isFixedPrior(this.backgroundPrior.flux)) {
      slots.push({ group: "background", field: "flux", prior: this.backgroundPrior.flux });
    }
    if (this.fitFocus) {
      if (!isFixedPrior(this.focusPrior.scale_col)) {
        slots.push({ group: "focus", field: "scale_col", prior: this.focusPrior.scale_col });
      }
      if (!isFixedPrior(this.focusPrior.scale_row)) {
        slots.push({ group: "focus", field: "scale_row", prior: this.focusPrior.scale_row });
      }
      if (!isFixedPrior(this.focusPrior.rotation_angle)) {
        slots.push({
          group: "focus",
          field: "rotation_angle",
          prior: this.focusPrior.rotation_angle,
        });
      }
    }
    if (this.fitMotion) {
      if (!isFixedPrior(motionPrior.shift_col)) {
        slots.push({ group: "motion", field: "shift_col", prior: motionPrior.shift_col });
      }
      if (!isFixedPrior(motionPrior.shift_row)) {
        slots.push({ group: "motion", field: "shift_row", prior: motionPrior.shift_row });
      }
    }
    return slots;
  }

  private applyVectorToParams(
    base: TpfModelParameters,
    slots: readonly ParamSlot[],
    vec: ArrayLike<number>,
    out: TpfModelParameters,
  ): void {
    for (let i = 0; i < base.stars.length; i++) {
      out.stars[i].col = base.stars[i].col;
      out.stars[i].row = base.stars[i].row;
      out.stars[i].flux = base.stars[i].flux;
    }
    out.background.flux = base.background.flux;
    out.focus.scale_col = base.focus.scale_col;
    out.focus.scale_row = base.focus.scale_row;
    out.focus.rotation_angle = base.focus.rotation_angle;
    out.motion.shift_col = base.motion.shift_col;
    out.motion.shift_row = base.motion.shift_row;

    for (let s = 0; s < slots.length; s++) {
      const slot = slots[s];
      const val = vec[s];
      switch (slot.group) {
        case "star":
          out.stars[slot.starIndex][slot.field] = val;
          break;
        case "background":
          out.background.flux = val;
          break;
        case "focus":
          out.focus[slot.field] = val;
          break;
        case "motion":
          out.motion[slot.field] = val;
          break;
      }
    }
  }

  /** Fits the model to a single-cadence pixel image. */
  fit(data: ArrayLike<number>, options: TpfFitOptions = {}): TpfFitResult {
    const lossFunction = options.lossFunction ?? "poisson";
    const optimizerMethod = options.optimizerMethod ?? "powell";
    const tol = options.tol ?? 1e-4;

    const motionPrior = this.resolveMotionPrior(options.posCorr1, options.posCorr2);
    const baseParams = this.getInitialGuesses(options.posCorr1, options.posCorr2);
    const slots = this.buildFreeSlots(motionPrior);
    const freeCount = slots.length;

    const x0 = new Float64Array(freeCount);
    const initialSteps = new Array<number>(freeCount);
    for (let s = 0; s < freeCount; s++) {
      x0[s] = priorMean(slots[s].prior);
      initialSteps[s] = priorStepScale(slots[s].prior);
    }

    const [rowdim, coldim] = this.prfModel.shape;
    const frameSize = rowdim * coldim;
    const modelImage = new Float64Array(frameSize);
    const workParams: TpfModelParameters = {
      stars: baseParams.stars.map((st) => ({ ...st })),
      background: { ...baseParams.background },
      focus: { ...baseParams.focus },
      motion: { ...baseParams.motion },
    };

    const objective = (vec: Float64Array): number => {
      this.applyVectorToParams(baseParams, slots, vec, workParams);
      const priorCost = this.logpPrior(workParams, motionPrior);
      if (!Number.isFinite(priorCost)) return Infinity;
      this.predict(workParams, modelImage);
      const likelihoodCost =
        lossFunction === "poisson"
          ? poissonNegativeLogLikelihood(data, modelImage)
          : gaussianNegativeLogLikelihood(data, modelImage, options.errors);
      if (!Number.isFinite(likelihoodCost)) return Infinity;
      return likelihoodCost + priorCost;
    };

    // Choose the better feasible starting point between prior means and optional warm start.
    let startX = x0;
    const fPrior = objective(x0);
    if (options.warmStart != null && options.warmStart.length === freeCount) {
      const candidate = options.warmStart.slice();
      // If pos_corr was updated for this cadence, adopt the new motion prior mean in the warm start.
      for (let s = 0; s < freeCount; s++) {
        const slot = slots[s];
        if (slot.group === "motion") {
          if (
            slot.field === "shift_col" &&
            options.posCorr1 != null &&
            Number.isFinite(options.posCorr1) &&
            Math.abs(options.posCorr1) < 50
          ) {
            candidate[s] = options.posCorr1;
          } else if (
            slot.field === "shift_row" &&
            options.posCorr2 != null &&
            Number.isFinite(options.posCorr2) &&
            Math.abs(options.posCorr2) < 50
          ) {
            candidate[s] = options.posCorr2;
          }
        }
      }
      const fWarm = objective(candidate);
      if (Number.isFinite(fWarm) && (!Number.isFinite(fPrior) || fWarm < fPrior)) {
        startX = candidate;
      }
    }

    const opt =
      optimizerMethod === "nelder-mead"
        ? minimizeNelderMead(objective, startX, {
            maxIter: options.maxIter ?? 200 * Math.max(1, freeCount),
            tol,
            initialSteps,
          })
        : minimizePowell(objective, startX, {
            maxIter: options.maxIter ?? 200,
            tol,
            initialSteps,
          });

    const fittedParams: TpfModelParameters = {
      stars: baseParams.stars.map((st) => ({ ...st })),
      background: { ...baseParams.background },
      focus: { ...baseParams.focus },
      motion: { ...baseParams.motion },
    };
    this.applyVectorToParams(baseParams, slots, opt.x, fittedParams);
    const predictedImage = this.predict(fittedParams);
    const residualImage = new Float64Array(frameSize);
    for (let p = 0; p < frameSize; p++) {
      residualImage[p] = data[p] - predictedImage[p];
    }

    return {
      parameters: fittedParams,
      predictedImage,
      residualImage,
      lossValue: opt.fun,
      iterations: opt.iterations,
      evaluations: opt.evaluations,
      converged: opt.converged,
    };
  }

  /** Extracts the free-parameter vector from a fitted `TpfModelParameters` for warm-starting the next cadence. */
  extractFreeVector(
    params: TpfModelParameters,
    posCorr1?: number | null,
    posCorr2?: number | null,
  ): Float64Array {
    const motionPrior = this.resolveMotionPrior(posCorr1, posCorr2);
    const slots = this.buildFreeSlots(motionPrior);
    const vec = new Float64Array(slots.length);
    for (let s = 0; s < slots.length; s++) {
      const slot = slots[s];
      switch (slot.group) {
        case "star":
          vec[s] = params.stars[slot.starIndex][slot.field];
          break;
        case "background":
          vec[s] = params.background.flux;
          break;
        case "focus":
          vec[s] = params.focus[slot.field];
          break;
        case "motion":
          vec[s] = params.motion[slot.field];
          break;
      }
    }
    return vec;
  }

  /**
   * Computes the conditional Fisher-information 1-sigma flux uncertainty for `starIndex`
   * at the MAP parameter estimate.
   */
  estimateStarFluxError(
    params: TpfModelParameters,
    predictedImage: Float64Array,
    data: ArrayLike<number>,
    starIndex: number,
    lossFunction: PrfLossFunction,
    errors?: ArrayLike<number> | null,
  ): number {
    const starPrior = this.starPriors[starIndex];
    if (isFixedPrior(starPrior.flux)) return 0;

    const star = params.stars[starIndex];
    const unitPrf = this.prfModel.evaluate(
      star.col + params.motion.shift_col,
      star.row + params.motion.shift_row,
      1,
      params.focus.scale_col,
      params.focus.scale_row,
      params.focus.rotation_angle,
    );

    let fisher = 0;
    for (let i = 0; i < data.length; i++) {
      if (!Number.isFinite(data[i])) continue;
      const p = unitPrf[i];
      if (!Number.isFinite(p)) continue;
      if (lossFunction === "poisson") {
        const m = predictedImage[i];
        if (Number.isFinite(m) && m > 0) {
          fisher += (p * p) / m;
        }
      } else {
        const err = errors != null ? errors[i] : 1;
        const sigma = Number.isFinite(err) && err > 0 ? err : 1;
        fisher += (p * p) / (sigma * sigma);
      }
    }
    if (starPrior.flux.kind === "gaussian" && starPrior.flux.variance > 0) {
      fisher += 1 / starPrior.flux.variance;
    }
    return fisher > 0 && Number.isFinite(fisher) ? 1 / Math.sqrt(fisher) : NaN;
  }
}

function finiteMedian(values: readonly number[]): number {
  if (values.length === 0) return NaN;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >>> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function finitePercentile(values: readonly number[], pct: number): number {
  if (values.length === 0) return NaN;
  const sorted = values.slice().sort((a, b) => a - b);
  const pos = (pct / 100) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function finiteStd(values: readonly number[]): number {
  const n = values.length;
  if (n === 0) return NaN;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += values[i];
  mean /= n;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / n);
}

function hasAnyFinite(values: ArrayLike<number>): boolean {
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) return true;
  }
  return false;
}

function resolveCentroidMask(frames: PrfPixelFrames, cadenceIndices: readonly number[]): boolean[] {
  const frameSize = frames.width * frames.height;
  if (frames.pipelineMask && frames.pipelineMask.length === frameSize) {
    if (frames.pipelineMask.some(Boolean)) {
      return Array.from(frames.pipelineMask);
    }
  }

  // Fallback to 3-sigma threshold mask on the median image (matching TargetPixelFile.create_threshold_mask).
  const medImg = new Float64Array(frameSize);
  const sample: number[] = [];
  for (let p = 0; p < frameSize; p++) {
    sample.length = 0;
    for (let i = 0; i < cadenceIndices.length; i++) {
      const row = frames.cadenceRows[cadenceIndices[i]];
      const v = frames.values[row * frameSize + p];
      if (Number.isFinite(v)) sample.push(v);
    }
    medImg[p] = finiteMedian(sample);
  }
  const finitePixels: number[] = [];
  for (let p = 0; p < frameSize; p++) {
    if (Number.isFinite(medImg[p])) finitePixels.push(medImg[p]);
  }
  const center = finiteMedian(finitePixels);
  const absDevs = finitePixels.map((v) => Math.abs(v - center));
  const mad = finiteMedian(absDevs);
  const cutoff = center + 3 * 1.4826 * mad;
  const mask = new Array<boolean>(frameSize);
  let selectedCount = 0;
  for (let p = 0; p < frameSize; p++) {
    const on = Number.isFinite(medImg[p]) && medImg[p] >= cutoff;
    mask[p] = on;
    if (on) selectedCount++;
  }
  if (selectedCount === 0) {
    mask.fill(true);
  }
  return mask;
}

function buildDefaultBackgroundPrior(
  frames: PrfPixelFrames,
  cadenceIndices: readonly number[],
  hasBackground: boolean,
): PrfBackgroundPrior {
  const frameSize = frames.width * frames.height;
  if (hasBackground && frames.background != null) {
    const bgSamples: number[] = [];
    for (let i = 0; i < cadenceIndices.length; i++) {
      const base = frames.cadenceRows[cadenceIndices[i]] * frameSize;
      for (let p = 0; p < frameSize; p++) {
        const v = frames.background[base + p];
        if (Number.isFinite(v)) bgSamples.push(v);
      }
    }
    const med = finiteMedian(bgSamples);
    const std = finiteStd(bgSamples);
    const mean = Number.isFinite(med) ? med : 0;
    const variance = Number.isFinite(std) && std > 0 ? std * std : Math.max(Math.abs(mean), 1.0);
    return { flux: { kind: "gaussian", mean, variance } };
  }

  // No flux_bkg data: estimate background from lower 50% of flux values (matching get_model).
  const allFlux: number[] = [];
  for (let i = 0; i < cadenceIndices.length; i++) {
    const base = frames.cadenceRows[cadenceIndices[i]] * frameSize;
    for (let p = 0; p < frameSize; p++) {
      const v = frames.values[base + p];
      if (Number.isFinite(v)) allFlux.push(v);
    }
  }
  const p50 = finitePercentile(allFlux, 50);
  const lowerHalf = allFlux.filter((v) => v <= p50);
  const med = finiteMedian(lowerHalf);
  const std = finiteStd(lowerHalf);
  const mean = Number.isFinite(med) ? med : 0;
  const variance = Number.isFinite(std) && std > 0 ? std * std : Math.max(Math.abs(mean), 1.0);
  return { flux: { kind: "gaussian", mean, variance } };
}

function buildDefaultStarPriors(
  frames: PrfPixelFrames,
  cadenceIndices: readonly number[],
  hasBackground: boolean,
  bgEstimate: number,
  targetId: string | number | null,
): PrfStarPrior[] {
  const width = frames.width;
  const height = frames.height;
  const frameSize = width * height;
  const mask = resolveCentroidMask(frames, cadenceIndices);

  const cols: number[] = [];
  const rows: number[] = [];
  let maxFluxSum = 0;
  let firstFluxSum = 0;
  let hasFirst = false;

  for (let i = 0; i < cadenceIndices.length; i++) {
    const base = frames.cadenceRows[cadenceIndices[i]] * frameSize;
    let totalMasked = 0;
    let weightedCol = 0;
    let weightedRow = 0;
    let totalFrameNet = 0;

    for (let r = 0; r < height; r++) {
      const rowCoord = frames.row + r + 0.5;
      const rowOffset = r * width;
      for (let c = 0; c < width; c++) {
        const p = rowOffset + c;
        const raw = frames.values[base + p];
        if (!Number.isFinite(raw)) continue;
        const net = hasBackground ? raw : raw - bgEstimate;
        totalFrameNet += net;
        if (mask[p]) {
          const weight = hasBackground ? raw : Math.max(net, 0);
          totalMasked += weight;
          weightedCol += (frames.column + c + 0.5) * weight;
          weightedRow += rowCoord * weight;
        }
      }
    }

    if (!hasFirst && Number.isFinite(totalFrameNet)) {
      firstFluxSum = totalFrameNet;
      hasFirst = true;
    }
    if (Number.isFinite(totalFrameNet) && totalFrameNet > maxFluxSum) {
      maxFluxSum = totalFrameNet;
    }
    if (totalMasked > 0) {
      cols.push(weightedCol / totalMasked);
      rows.push(weightedRow / totalMasked);
    }
  }

  const fallbackCol = frames.column + width / 2;
  const fallbackRow = frames.row + height / 2;
  const colMean = cols.length > 0 ? finiteMedian(cols) : fallbackCol;
  const rowMean = rows.length > 0 ? finiteMedian(rows) : fallbackRow;
  const colStd = cols.length > 0 ? finiteStd(cols) : 0;
  const rowStd = rows.length > 0 ? finiteStd(rows) : 0;
  const colVar = Math.max(Number.isFinite(colStd) ? colStd * colStd : 0, 1.0);
  const rowVar = Math.max(Number.isFinite(rowStd) ? rowStd * rowStd : 0, 1.0);

  const upperFlux = Math.max(2 * maxFluxSum, 2 * firstFluxSum + 1e-10, 1e-6);
  return [
    {
      col: { kind: "gaussian", mean: colMean, variance: colVar },
      row: { kind: "gaussian", mean: rowMean, variance: rowVar },
      flux: { kind: "uniform", lower: 0, upper: upperFlux },
      targetId,
    },
  ];
}

/**
 * Port of `lightkurve.prf.PRFPhotometry`: fits a `TpfModel` across a sequence of cadences.
 */
export class PrfPhotometry {
  readonly model: TpfModel;
  results: TpfFitResult[] = [];

  constructor(model: TpfModel) {
    this.model = model;
  }

  run(
    frames: readonly Float64Array[],
    options: {
      cadences?: readonly number[] | null;
      posCorr1?: ArrayLike<number> | null;
      posCorr2?: ArrayLike<number> | null;
      errors?: readonly (Float64Array | null)[] | null;
      lossFunction?: PrfLossFunction;
      optimizerMethod?: PrfOptimizerMethod;
      maxIter?: number;
      tol?: number;
      warmStart?: boolean;
    } = {},
  ): TpfFitResult[] {
    const indices = options.cadences != null ? options.cadences : frames.map((_, idx) => idx);
    this.results = [];
    let warmStart: Float64Array | null = null;

    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const posCorr1 = options.posCorr1 != null ? options.posCorr1[idx] : null;
      const posCorr2 = options.posCorr2 != null ? options.posCorr2[idx] : null;
      const fit = this.model.fit(frames[idx], {
        lossFunction: options.lossFunction,
        optimizerMethod: options.optimizerMethod,
        errors: options.errors?.[idx] ?? null,
        posCorr1,
        posCorr2,
        maxIter: options.maxIter,
        tol: options.tol,
        warmStart: options.warmStart ? warmStart : null,
      });
      this.results.push(fit);
      if (Number.isFinite(fit.lossValue)) {
        warmStart = this.model.extractFreeVector(fit.parameters, posCorr1, posCorr2);
      }
    }
    return this.results;
  }
}

/**
 * Extracts a Kepler/K2 PRF-fitted light curve from target pixel data and PRF calibration HDUs.
 * Mirrors `KeplerTargetPixelFile.get_model()`, `extract_prf_photometry()`, and `prf_lightcurve()`.
 */
export function extractPrfLightCurve(input: PrfInput, options: PrfOptions = {}): PrfResult {
  const missionRaw = input.mission?.trim() ?? "";
  const missionNorm = missionRaw.toLowerCase();
  if (missionNorm !== "kepler" && missionNorm !== "k2") {
    throw new Error(
      `PRF photometry is only supported for Kepler and K2 missions (received "${missionRaw || "unknown"}").`,
    );
  }
  if (input.channel == null) {
    throw new Error("Kepler CCD channel is required for PRF photometry.");
  }
  const { module, output } = channelToModuleOutput(input.channel);

  if (input.calibration == null) {
    throw new Error("Kepler PRF calibration data is required for PRF photometry.");
  }
  if (input.calibration.channel !== input.channel) {
    throw new Error(
      `PRF calibration channel (${input.calibration.channel}) does not match input channel (${input.channel}).`,
    );
  }

  const frames = input.pixelFrames;
  if (frames == null) {
    throw new Error("Target pixel frames are required for PRF photometry.");
  }
  const totalCadences = input.time.length;
  const width = frames.width;
  const height = frames.height;
  const frameSize = width * height;
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new RangeError(
      `Pixel frame dimensions must be positive integers (received ${width}x${height}).`,
    );
  }
  if (frames.cadenceRows.length !== totalCadences) {
    throw new RangeError(
      `cadenceRows length (${frames.cadenceRows.length}) must match time length (${totalCadences}).`,
    );
  }

  const cadenceIndices: number[] = [];
  if (options.cadences == null) {
    for (let c = 0; c < totalCadences; c++) cadenceIndices.push(c);
  } else {
    for (let i = 0; i < options.cadences.length; i++) {
      const c = options.cadences[i];
      if (!Number.isInteger(c) || c < 0 || c >= totalCadences) {
        throw new RangeError(
          `Cadence index ${String(c)} is out of bounds for ${totalCadences} cadences.`,
        );
      }
      cadenceIndices.push(c);
    }
  }

  const fitBackground = options.fit_background ?? true;
  const fitFocus = options.fit_focus ?? false;
  const fitMotion = options.fit_motion ?? false;
  const lossFunction: PrfLossFunction = options.loss_function ?? "poisson";
  const optimizerMethod: PrfOptimizerMethod = options.optimizer_method ?? "powell";
  const tol = options.tol ?? 1e-4;

  const hasBackground =
    frames.background != null &&
    frames.background.length === frames.values.length &&
    hasAnyFinite(frames.background);

  const estimatedBgPrior = buildDefaultBackgroundPrior(
    frames,
    cadenceIndices.length > 0 ? cadenceIndices : Array.from({ length: totalCadences }, (_, i) => i),
    hasBackground,
  );
  const backgroundPrior: PrfBackgroundPrior =
    options.background_prior ?? (fitBackground ? estimatedBgPrior : defaultBackgroundPrior());

  const starPriors: readonly PrfStarPrior[] =
    options.star_priors ??
    buildDefaultStarPriors(
      frames,
      cadenceIndices.length > 0
        ? cadenceIndices
        : Array.from({ length: totalCadences }, (_, i) => i),
      hasBackground,
      priorMean(estimatedBgPrior.flux),
      input.targetId ?? null,
    );

  if (starPriors.length === 0) {
    throw new Error("At least one star prior is required for PRF photometry.");
  }

  const starIndex = options.star_index ?? 0;
  if (!Number.isInteger(starIndex) || starIndex < 0 || starIndex >= starPriors.length) {
    throw new RangeError(
      `star_index (${String(starIndex)}) must be an integer in [0, ${starPriors.length - 1}].`,
    );
  }

  const prfModel = createKeplerPrfModel(
    input.calibration,
    [height, width],
    frames.column,
    frames.row,
  );
  const model = new TpfModel({
    starPriors,
    backgroundPrior,
    focusPrior: options.focus_prior ?? defaultFocusPrior(),
    motionPrior: options.motion_prior ?? defaultMotionPrior(),
    prfModel,
    fitBackground,
    fitFocus,
    fitMotion,
  });

  const flux = new Float64Array(totalCadences).fill(NaN);
  const fluxError = new Float64Array(totalCadences).fill(NaN);
  const backgroundFlux = new Float64Array(totalCadences).fill(NaN);
  const starCol = new Float64Array(totalCadences).fill(NaN);
  const starRow = new Float64Array(totalCadences).fill(NaN);
  const lossValues = new Float64Array(totalCadences).fill(NaN);
  const warnings: string[] = [EXPERIMENTAL_WARNING];

  const roundImage =
    frames.values instanceof Float32Array && frames.background instanceof Float32Array
      ? Math.fround
      : (value: number) => value;
  const frameBuffer = new Float64Array(frameSize);
  const hasErrors = frames.errors != null && frames.errors.length === frames.values.length;
  const errorBuffer = hasErrors ? new Float64Array(frameSize) : null;

  let fittedCadences = 0;
  let warmStart: Float64Array | null = null;

  for (let i = 0; i < cadenceIndices.length; i++) {
    const cadenceIdx = cadenceIndices[i];
    const rowIdx = frames.cadenceRows[cadenceIdx];
    const offset = rowIdx * frameSize;

    let finitePixels = 0;
    for (let p = 0; p < frameSize; p++) {
      const val = frames.values[offset + p];
      // NumPy preserves float32 when both image operands have that dtype.
      const total = hasBackground ? roundImage(val + frames.background![offset + p]) : val;
      frameBuffer[p] = total;
      if (Number.isFinite(total)) finitePixels++;
      if (errorBuffer != null) {
        errorBuffer[p] = frames.errors![offset + p];
      }
    }
    if (finitePixels === 0) {
      continue;
    }

    const posCorr1 = input.posCorr1 != null ? input.posCorr1[cadenceIdx] : null;
    const posCorr2 = input.posCorr2 != null ? input.posCorr2[cadenceIdx] : null;

    const fit = model.fit(frameBuffer, {
      lossFunction,
      optimizerMethod,
      errors: errorBuffer,
      posCorr1,
      posCorr2,
      maxIter: options.max_iter,
      tol,
      warmStart: options.warm_start ? warmStart : null,
    });

    if (Number.isFinite(fit.lossValue)) {
      const targetStar = fit.parameters.stars[starIndex];
      flux[cadenceIdx] = targetStar.flux;
      fluxError[cadenceIdx] = model.estimateStarFluxError(
        fit.parameters,
        fit.predictedImage,
        frameBuffer,
        starIndex,
        lossFunction,
        errorBuffer,
      );
      backgroundFlux[cadenceIdx] = fit.parameters.background.flux;
      starCol[cadenceIdx] = targetStar.col;
      starRow[cadenceIdx] = targetStar.row;
      lossValues[cadenceIdx] = fit.lossValue;
      fittedCadences++;
      warmStart = model.extractFreeVector(fit.parameters, posCorr1, posCorr2);
    }
  }

  const diagnostics: PrfDiagnostics = {
    method: "prf",
    reference: PRF_REFERENCE,
    channel: input.channel,
    module,
    output,
    fittedCadences,
    totalCadences,
    starCount: starPriors.length,
    fitBackground,
    fitFocus,
    fitMotion,
    backgroundFlux,
    starCol,
    starRow,
    lossValues,
    warnings,
  };

  return { flux, fluxError, diagnostics };
}
