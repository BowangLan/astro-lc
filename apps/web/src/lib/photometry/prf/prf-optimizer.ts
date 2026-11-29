/*! Bayesian priors, Poisson/Gaussian negative log-likelihoods, and derivative-free optimizers
 * (Powell direction-set and Nelder-Mead simplex) for Kepler PRF photometry.
 * Adapted from Lightkurve and oktopus, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * TPFModel & FixedValuePrior:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/tpfmodel.py
 */
import type { PrfPriorSpec } from "./prf-types";

const TWO_PI = 2 * Math.PI;
const GOLD = 1.618033988749895;
const CGOLD = 0.3819660112501051;
const BRENT_ZEPS = 1e-11;

export interface OptimizationOptions {
  maxIter?: number;
  tol?: number;
  initialSteps?: readonly number[];
}

export interface OptimizationResult {
  x: Float64Array;
  fun: number;
  iterations: number;
  evaluations: number;
  converged: boolean;
}

/** Returns true if a prior fixes a parameter to a single value (zero degrees of freedom). */
export function isFixedPrior(spec: PrfPriorSpec): boolean {
  if (spec.kind === "fixed") return true;
  if (spec.kind === "uniform") return spec.lower === spec.upper;
  return spec.variance === 0;
}

/** Returns the mean (initial guess) of a prior specification, matching `oktopus.Prior.mean`. */
export function priorMean(spec: PrfPriorSpec): number {
  switch (spec.kind) {
    case "fixed":
      return spec.value;
    case "gaussian":
      return spec.mean;
    case "uniform":
      return 0.5 * (spec.lower + spec.upper);
  }
}

/** Returns a characteristic initial optimization step scale derived from a prior. */
export function priorStepScale(spec: PrfPriorSpec): number {
  switch (spec.kind) {
    case "fixed":
      return 0;
    case "gaussian":
      if (spec.variance > 0 && Number.isFinite(spec.variance)) {
        return Math.max(Math.min(Math.sqrt(spec.variance) * 0.5, 1e6), 1e-4);
      }
      return 1e-2;
    case "uniform": {
      const span = spec.upper - spec.lower;
      if (span > 0 && Number.isFinite(span)) {
        return Math.max(Math.min(span * 0.05, 1e6), 1e-4);
      }
      return 1e-2;
    }
  }
}

/**
 * Evaluates the negative log probability density of a prior at `value`,
 * matching `oktopus.GaussianPrior`, `oktopus.UniformPrior`, and `FixedValuePrior`.
 */
export function evaluatePrior(spec: PrfPriorSpec, value: number): number {
  if (!Number.isFinite(value)) return Infinity;
  switch (spec.kind) {
    case "fixed":
      return value === spec.value ? 0 : Infinity;
    case "gaussian": {
      const { mean, variance } = spec;
      if (!Number.isFinite(mean) || !Number.isFinite(variance) || variance < 0) {
        return Infinity;
      }
      if (variance === 0) {
        return value === mean ? 0 : Infinity;
      }
      const diff = value - mean;
      return 0.5 * ((diff * diff) / variance + Math.log(TWO_PI * variance));
    }
    case "uniform": {
      const { lower, upper } = spec;
      if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > upper) {
        return Infinity;
      }
      if (value < lower || value > upper) {
        return Infinity;
      }
      const span = upper - lower;
      return span > 0 ? Math.log(span) : 0;
    }
  }
}

/**
 * Computes the Poisson negative log-likelihood `sum(model - data * log(model))`
 * over finite data pixels, matching `oktopus.PoissonLikelihood`.
 * Returns `+Infinity` if any predicted pixel corresponding to a finite data pixel is `<= 0` or non-finite.
 */
export function poissonNegativeLogLikelihood(
  data: ArrayLike<number>,
  model: ArrayLike<number>,
): number {
  const n = data.length;
  let loss = 0;
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    const d = data[i];
    if (!Number.isFinite(d)) continue;
    const m = model[i];
    if (!Number.isFinite(m) || m <= 0) {
      return Infinity;
    }
    loss += m - d * Math.log(m);
    validCount++;
  }
  return validCount > 0 ? loss : Infinity;
}

/**
 * Computes the Gaussian negative log-likelihood `0.5 * sum(((data - model) / sigma)^2)`
 * over finite data pixels. Uses unit variance where `errors` is absent or non-positive.
 */
export function gaussianNegativeLogLikelihood(
  data: ArrayLike<number>,
  model: ArrayLike<number>,
  errors?: ArrayLike<number> | null,
): number {
  const n = data.length;
  let loss = 0;
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    const d = data[i];
    if (!Number.isFinite(d)) continue;
    const m = model[i];
    if (!Number.isFinite(m)) {
      return Infinity;
    }
    const err = errors != null ? errors[i] : 1;
    const sigma = Number.isFinite(err) && err > 0 ? err : 1;
    const residual = (d - m) / sigma;
    loss += 0.5 * residual * residual;
    validCount++;
  }
  return validCount > 0 ? loss : Infinity;
}

function safeEval(fn: (x: Float64Array) => number, x: Float64Array): number {
  const v = fn(x);
  return Number.isFinite(v) ? v : Infinity;
}

/**
 * 1D line minimization along `x + alpha * dir` using adaptive bracketing followed by
 * Brent's parabolic/golden-section search with safe `+Infinity` boundary handling.
 */
function minimizeLine(
  fn: (x: Float64Array) => number,
  x: Float64Array,
  dir: Float64Array,
  fx0: number,
  tol: number,
  scratch: Float64Array,
  evalCounter: { count: number },
): { alpha: number; fval: number } {
  const n = x.length;
  const g = (alpha: number): number => {
    for (let i = 0; i < n; i++) {
      scratch[i] = x[i] + alpha * dir[i];
    }
    evalCounter.count++;
    return safeEval(fn, scratch);
  };

  // Phase 1: Bracket a 1D minimum starting from alpha = 0 (with known finite value fx0).
  let ax = 0;
  let fa = fx0;
  let step = 1.0;

  let bx = step;
  let fb = g(bx);
  let hasBracket = false;
  let cx = 0;
  let fc = Infinity;

  if (fb >= fa) {
    const bxNeg = -step;
    const fbNeg = g(bxNeg);
    if (fbNeg < fa) {
      bx = bxNeg;
      fb = fbNeg;
    } else if (Number.isFinite(fb) && Number.isFinite(fbNeg)) {
      // Already bracketed on [-step, 0, +step].
      ax = -step;
      fa = fbNeg;
      cx = step;
      fc = fb;
      bx = 0;
      fb = fx0;
      hasBracket = true;
    } else {
      // One or both sides hit a hard boundary (+Infinity); shrink step to locate feasible region.
      let leftBound = -step;
      let rightBound = step;
      let foundBetter = false;
      for (let shrink = 0; shrink < 14; shrink++) {
        step *= 0.25;
        const fPos = g(step);
        if (fPos < fa) {
          bx = step;
          fb = fPos;
          foundBetter = true;
          break;
        }
        rightBound = step;
        const fNeg = g(-step);
        if (fNeg < fa) {
          bx = -step;
          fb = fNeg;
          foundBetter = true;
          break;
        }
        leftBound = -step;
        if (Number.isFinite(fPos) && Number.isFinite(fNeg)) {
          ax = -step;
          fa = fNeg;
          bx = 0;
          fb = fx0;
          cx = step;
          fc = fPos;
          hasBracket = true;
          break;
        }
      }
      if (!foundBetter && !hasBracket) {
        ax = leftBound;
        bx = 0;
        fb = fx0;
        cx = rightBound;
        hasBracket = true;
      }
    }
  }

  if (!hasBracket) {
    // Expand downhill from ax -> bx (where fb < fa) until fc >= fb (including +Infinity walls).
    cx = bx + GOLD * (bx - ax);
    fc = g(cx);
    for (let expand = 0; expand < 60 && fc < fb; expand++) {
      // Optional safeguarded parabolic step when all three evaluations are finite.
      let u: number;
      if (Number.isFinite(fa) && Number.isFinite(fb) && Number.isFinite(fc)) {
        const r = (bx - ax) * (fb - fc);
        const q = (bx - cx) * (fb - fa);
        const denom = 2 * Math.max(Math.abs(q - r), 1e-20) * (q - r >= 0 ? 1 : -1);
        const uCand = bx - ((bx - cx) * q - (bx - ax) * r) / denom;
        const uLim = bx + 20 * (cx - bx);
        const dirSign = cx - bx >= 0 ? 1 : -1;
        if ((uCand - bx) * dirSign > 0 && (uCand - cx) * dirSign < 0) {
          const fu = g(uCand);
          if (fu < fc) {
            ax = bx;
            fa = fb;
            bx = uCand;
            fb = fu;
            break;
          } else if (fu > fb) {
            cx = uCand;
            fc = fu;
            break;
          }
          u = cx + GOLD * (cx - bx);
        } else if ((uCand - cx) * dirSign > 0 && (uCand - uLim) * dirSign < 0) {
          const fu = g(uCand);
          if (fu < fc) {
            bx = cx;
            fb = fc;
            cx = uCand;
            fc = fu;
            u = cx + GOLD * (cx - bx);
          } else {
            ax = bx;
            fa = fb;
            bx = cx;
            fb = fc;
            cx = uCand;
            fc = fu;
            break;
          }
        } else {
          u = cx + GOLD * (cx - bx);
        }
      } else {
        u = cx + GOLD * (cx - bx);
      }

      if (!Number.isFinite(u) || Math.abs(u) > 1e12) {
        break;
      }
      ax = bx;
      fa = fb;
      bx = cx;
      fb = fc;
      cx = u;
      fc = g(cx);
    }
  }

  // Phase 2: Brent's 1D minimization on [a, b] starting from best interior point xMin = bx.
  let a = ax < cx ? ax : cx;
  let b = ax < cx ? cx : ax;
  let xMin = bx;
  let fx = fb;
  if (fx > fx0) {
    xMin = 0;
    fx = fx0;
  }
  let w = xMin;
  let v = xMin;
  let fw = fx;
  let fv = fx;
  let d = 0;
  let e = 0;

  const lineTol = Math.min(Math.max(tol * 0.1, 1e-8), 1e-5);
  for (let iter = 0; iter < 80; iter++) {
    const xm = 0.5 * (a + b);
    const tol1 = lineTol * Math.abs(xMin) + BRENT_ZEPS;
    const tol2 = 2 * tol1;
    if (Math.abs(xMin - xm) <= tol2 - 0.5 * (b - a)) {
      break;
    }

    let useGolden = true;
    if (Math.abs(e) > tol1 && Number.isFinite(fx) && Number.isFinite(fw) && Number.isFinite(fv)) {
      const r = (xMin - w) * (fx - fv);
      let q = (xMin - v) * (fx - fw);
      let p = (xMin - v) * q - (xMin - w) * r;
      q = 2 * (q - r);
      if (q > 0) p = -p;
      q = Math.abs(q);
      const etemp = e;
      e = d;
      if (Math.abs(p) < Math.abs(0.5 * q * etemp) && p > q * (a - xMin) && p < q * (b - xMin)) {
        d = p / q;
        const uCand = xMin + d;
        if (uCand - a < tol2 || b - uCand < tol2) {
          d = xm - xMin >= 0 ? tol1 : -tol1;
        }
        useGolden = false;
      }
    }

    if (useGolden) {
      e = xMin >= xm ? a - xMin : b - xMin;
      d = CGOLD * e;
    }

    const u = Math.abs(d) >= tol1 ? xMin + d : xMin + (d >= 0 ? tol1 : -tol1);
    const fu = g(u);

    if (fu <= fx) {
      if (u >= xMin) a = xMin;
      else b = xMin;
      v = w;
      fv = fw;
      w = xMin;
      fw = fx;
      xMin = u;
      fx = fu;
    } else {
      if (u < xMin) a = u;
      else b = u;
      if (Number.isFinite(fu)) {
        if (fu <= fw || w === xMin) {
          v = w;
          fv = fw;
          w = u;
          fw = fu;
        } else if (fu <= fv || v === xMin || v === w) {
          v = u;
          fv = fu;
        }
      }
    }
  }

  return { alpha: xMin, fval: fx };
}

/**
 * Derivative-free minimization using Powell's conjugate direction-set method
 * (Powell 1964 / Numerical Recipes / `scipy.optimize.minimize(method="Powell")`).
 */
export function minimizePowell(
  fn: (x: Float64Array) => number,
  x0: ArrayLike<number>,
  options: OptimizationOptions = {},
): OptimizationResult {
  const n = x0.length;
  const x = Float64Array.from(x0);
  const maxIter = Math.max(1, Math.floor(options.maxIter ?? 200));
  const tol = options.tol ?? 1e-4;
  const evalCounter = { count: 1 };
  let fval = safeEval(fn, x);

  if (n === 0 || !Number.isFinite(fval)) {
    return {
      x,
      fun: fval,
      iterations: 0,
      evaluations: evalCounter.count,
      converged: n === 0 && Number.isFinite(fval),
    };
  }

  // Initialize direction set scaled by characteristic parameter steps.
  const directions: Float64Array[] = [];
  for (let i = 0; i < n; i++) {
    const dir = new Float64Array(n);
    const step = options.initialSteps?.[i];
    dir[i] = step !== undefined && Number.isFinite(step) && step > 0 ? step : 1.0;
    directions.push(dir);
  }

  const xStart = new Float64Array(n);
  const xExtrap = new Float64Array(n);
  const scratch = new Float64Array(n);
  let iterations = 0;
  let converged = false;

  for (let iter = 0; iter < maxIter; iter++) {
    iterations = iter + 1;
    xStart.set(x);
    const fStart = fval;
    let bigIdx = 0;
    let maxDecrease = 0;

    for (let i = 0; i < n; i++) {
      const dir = directions[i];
      const fPrev = fval;
      const line = minimizeLine(fn, x, dir, fval, tol, scratch, evalCounter);
      if (line.fval < fval && line.alpha !== 0) {
        for (let j = 0; j < n; j++) {
          x[j] += line.alpha * dir[j];
        }
        fval = line.fval;
      }
      const decrease = fPrev - fval;
      if (decrease > maxDecrease) {
        maxDecrease = decrease;
        bigIdx = i;
      }
    }

    // Check convergence using both parameter movement and objective reduction so large
    // negative Poisson log-likelihoods still converge tightly.
    let maxRelDx = 0;
    for (let j = 0; j < n; j++) {
      const denom = Math.max(1, Math.abs(x[j]));
      const rel = Math.abs(x[j] - xStart[j]) / denom;
      if (rel > maxRelDx) maxRelDx = rel;
    }
    const fDrop = fStart - fval;
    const fScale = Math.abs(fStart) + Math.abs(fval);
    if (
      (maxRelDx <= tol && fDrop <= Math.max(tol, 1e-8 * fScale)) ||
      (maxRelDx <= tol * 0.01 && fDrop <= 1e-9)
    ) {
      converged = true;
      break;
    }

    // Extrapolated point and Powell's modified direction replacement test.
    const dNew = new Float64Array(n);
    let dNormSq = 0;
    for (let j = 0; j < n; j++) {
      const dj = x[j] - xStart[j];
      dNew[j] = dj;
      dNormSq += dj * dj;
      xExtrap[j] = 2 * x[j] - xStart[j];
    }

    if (dNormSq === 0) {
      converged = true;
      break;
    }

    evalCounter.count++;
    const fExtrap = safeEval(fn, xExtrap);
    if (fExtrap < fStart) {
      const t =
        2 * (fStart - 2 * fval + fExtrap) * (fStart - fval - maxDecrease) ** 2 -
        maxDecrease * (fStart - fExtrap) ** 2;
      if (t < 0) {
        const line = minimizeLine(fn, x, dNew, fval, tol, scratch, evalCounter);
        if (line.fval < fval && line.alpha !== 0) {
          for (let j = 0; j < n; j++) {
            x[j] += line.alpha * dNew[j];
          }
          fval = line.fval;
        }
        directions[bigIdx] = directions[n - 1];
        directions[n - 1] = dNew;
      }
    }
  }

  return {
    x,
    fun: fval,
    iterations,
    evaluations: evalCounter.count,
    converged,
  };
}

/**
 * Derivative-free minimization using the Nelder-Mead downhill simplex algorithm
 * (Nelder & Mead 1965 / `scipy.optimize.minimize(method="Nelder-Mead")`).
 */
export function minimizeNelderMead(
  fn: (x: Float64Array) => number,
  x0: ArrayLike<number>,
  options: OptimizationOptions = {},
): OptimizationResult {
  const n = x0.length;
  const start = Float64Array.from(x0);
  const maxIter = Math.max(1, Math.floor(options.maxIter ?? 200 * Math.max(1, n)));
  const tol = options.tol ?? 1e-4;
  let evaluations = 1;
  const f0 = safeEval(fn, start);

  if (n === 0 || !Number.isFinite(f0)) {
    return {
      x: start,
      fun: f0,
      iterations: 0,
      evaluations,
      converged: n === 0 && Number.isFinite(f0),
    };
  }

  // Build initial simplex of n + 1 vertices inside the feasible domain.
  const simplex: Float64Array[] = [start];
  const fvals = new Float64Array(n + 1);
  fvals[0] = f0;

  for (let i = 0; i < n; i++) {
    const baseStep =
      options.initialSteps?.[i] !== undefined &&
      Number.isFinite(options.initialSteps[i]) &&
      options.initialSteps[i] > 0
        ? options.initialSteps[i]
        : start[i] !== 0
          ? 0.05 * Math.abs(start[i])
          : 0.0025;

    let step = baseStep;
    const vertex = start.slice();
    let fv = Infinity;
    for (let attempt = 0; attempt < 10; attempt++) {
      vertex[i] = start[i] + step;
      evaluations++;
      fv = safeEval(fn, vertex);
      if (Number.isFinite(fv)) break;

      vertex[i] = start[i] - step;
      evaluations++;
      fv = safeEval(fn, vertex);
      if (Number.isFinite(fv)) break;

      step *= 0.25;
    }
    simplex.push(vertex);
    fvals[i + 1] = fv;
  }

  const order = Array.from({ length: n + 1 }, (_, i) => i);
  const centroid = new Float64Array(n);
  const reflected = new Float64Array(n);
  const candidate = new Float64Array(n);

  const alpha = 1.0;
  const gamma = 2.0;
  const rho = 0.5;
  const sigma = 0.5;

  let iterations = 0;
  let converged = false;

  for (let iter = 0; iter < maxIter; iter++) {
    order.sort((a, b) => fvals[a] - fvals[b]);
    const best = order[0];
    const secondWorst = order[n - 1];
    const worst = order[n];

    // Convergence test on simplex diameter and objective spread.
    let maxRelSpread = 0;
    let maxFSpread = 0;
    const bestX = simplex[best];
    const bestF = fvals[best];
    for (let k = 1; k <= n; k++) {
      const idx = order[k];
      const vx = simplex[idx];
      for (let j = 0; j < n; j++) {
        const rel = Math.abs(vx[j] - bestX[j]) / Math.max(1, Math.abs(bestX[j]));
        if (rel > maxRelSpread) maxRelSpread = rel;
      }
      const df = Math.abs(fvals[idx] - bestF);
      if (df > maxFSpread) maxFSpread = df;
    }
    if (maxRelSpread <= tol && maxFSpread <= Math.max(tol, 1e-8 * (Math.abs(bestF) + 1))) {
      converged = true;
      break;
    }

    iterations = iter + 1;

    // Centroid of best n vertices (excluding worst).
    centroid.fill(0);
    for (let k = 0; k < n; k++) {
      const vx = simplex[order[k]];
      for (let j = 0; j < n; j++) {
        centroid[j] += vx[j];
      }
    }
    for (let j = 0; j < n; j++) {
      centroid[j] /= n;
    }

    const worstX = simplex[worst];

    // Reflection
    for (let j = 0; j < n; j++) {
      reflected[j] = centroid[j] + alpha * (centroid[j] - worstX[j]);
    }
    evaluations++;
    const fReflected = safeEval(fn, reflected);

    if (fReflected < fvals[best]) {
      // Expansion
      for (let j = 0; j < n; j++) {
        candidate[j] = centroid[j] + gamma * (reflected[j] - centroid[j]);
      }
      evaluations++;
      const fExpanded = safeEval(fn, candidate);
      if (fExpanded < fReflected) {
        simplex[worst].set(candidate);
        fvals[worst] = fExpanded;
      } else {
        simplex[worst].set(reflected);
        fvals[worst] = fReflected;
      }
    } else if (fReflected < fvals[secondWorst]) {
      simplex[worst].set(reflected);
      fvals[worst] = fReflected;
    } else {
      // Contraction (outside or inside)
      let shrunk = false;
      if (fReflected < fvals[worst]) {
        for (let j = 0; j < n; j++) {
          candidate[j] = centroid[j] + rho * (reflected[j] - centroid[j]);
        }
        evaluations++;
        const fContract = safeEval(fn, candidate);
        if (fContract <= fReflected) {
          simplex[worst].set(candidate);
          fvals[worst] = fContract;
        } else {
          shrunk = true;
        }
      } else {
        for (let j = 0; j < n; j++) {
          candidate[j] = centroid[j] - rho * (centroid[j] - worstX[j]);
        }
        evaluations++;
        const fContract = safeEval(fn, candidate);
        if (fContract < fvals[worst]) {
          simplex[worst].set(candidate);
          fvals[worst] = fContract;
        } else {
          shrunk = true;
        }
      }

      if (shrunk) {
        for (let k = 1; k <= n; k++) {
          const idx = order[k];
          const vx = simplex[idx];
          for (let j = 0; j < n; j++) {
            vx[j] = bestX[j] + sigma * (vx[j] - bestX[j]);
          }
          evaluations++;
          fvals[idx] = safeEval(fn, vx);
        }
      }
    }
  }

  order.sort((a, b) => fvals[a] - fvals[b]);
  const bestIdx = order[0];
  return {
    x: simplex[bestIdx].slice(),
    fun: fvals[bestIdx],
    iterations,
    evaluations,
    converged,
  };
}
