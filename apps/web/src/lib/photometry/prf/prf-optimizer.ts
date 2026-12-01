/*! Bayesian priors, Poisson/Gaussian negative log-likelihoods, and derivative-free optimizers
 * (Powell direction-set and Nelder-Mead simplex) for Kepler PRF photometry.
 * Adapted from Lightkurve and oktopus, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Powell/Brent/bracket adapted from SciPy, Copyright (c) 2001-2002 Enthought, Inc.
 * BSD-3-Clause; see SCIPY-LICENSE.
 * https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/optimize/_optimize.py
 * Sources pinned to the port's reference revision:
 * oktopus priors/likelihood, Copyright (c) 2017 Zé Vinícius; MIT, see OKTOPUS-LICENSE.
 * https://github.com/mirca/oktopus/blob/0608ef58c3e43e05cff2b0fb283a159aea76eef1/oktopus/prior.py
 * https://github.com/mirca/oktopus/blob/0608ef58c3e43e05cff2b0fb283a159aea76eef1/oktopus/likelihood.py
 * TPFModel & FixedValuePrior:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/tpfmodel.py
 */
import { pairwiseSum } from "../sap/sap-numerics";
import type { PrfPriorSpec } from "./prf-types";

const GOLD = 1.618034;
const CGOLD = 0.381966;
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
      // oktopus omits the Gaussian normalization constant.
      return (diff * diff) / (2 * variance);
    }
    case "uniform": {
      const { lower, upper } = spec;
      if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > upper) {
        return Infinity;
      }
      if (lower !== upper && (value < lower || value >= upper)) {
        return Infinity;
      }
      const span = upper - lower;
      return span > 0 ? -Math.log(1 / span) : value === lower ? 0 : Infinity;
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
  const terms = new Float64Array(n);
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    const d = data[i];
    if (!Number.isFinite(d)) continue;
    const m = model[i];
    if (!Number.isFinite(m) || m <= 0) {
      return Infinity;
    }
    terms[i] = m - d * Math.log(m);
    validCount++;
  }
  return validCount > 0 ? pairwiseSum(terms) : Infinity;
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

/** SciPy's unbounded Powell line search: bracket (0, 1), then Brent. */
function minimizeLine(
  fn: (x: Float64Array) => number,
  x: Float64Array,
  dir: Float64Array,
  fx0: number,
  tol: number,
  scratch: Float64Array,
  evalCounter: { count: number },
): { alpha: number; fval: number } {
  if (!dir.some((value) => value !== 0)) return { alpha: 0, fval: fx0 };
  const g = (alpha: number): number => {
    for (let i = 0; i < x.length; i++) scratch[i] = x[i] + alpha * dir[i];
    evalCounter.count++;
    return safeEval(fn, scratch);
  };

  let ax = 0;
  let bx = 1;
  let fa = g(ax);
  let fb = g(bx);
  if (fa < fb) {
    [ax, bx] = [bx, ax];
    [fa, fb] = [fb, fa];
  }
  let cx = bx + GOLD * (bx - ax);
  let fc = g(cx);
  let expansions = 0;
  while (fc < fb && expansions++ < 1000) {
    const tmp1 = (bx - ax) * (fb - fc);
    const tmp2 = (bx - cx) * (fb - fa);
    const val = tmp2 - tmp1;
    const denom = 2 * (Math.abs(val) < 1e-21 ? 1e-21 : val);
    let w = bx - ((bx - cx) * tmp2 - (bx - ax) * tmp1) / denom;
    const wlim = bx + 110 * (cx - bx);
    let fw: number;
    if ((w - cx) * (bx - w) > 0) {
      fw = g(w);
      if (fw < fc) {
        ax = bx;
        bx = w;
        fa = fb;
        fb = fw;
        break;
      } else if (fw > fb) {
        cx = w;
        fc = fw;
        break;
      }
      w = cx + GOLD * (cx - bx);
      fw = g(w);
    } else if ((w - wlim) * (wlim - cx) >= 0) {
      w = wlim;
      fw = g(w);
    } else if ((w - wlim) * (cx - w) > 0) {
      fw = g(w);
      if (fw < fc) {
        bx = cx;
        cx = w;
        w = cx + GOLD * (cx - bx);
        fb = fc;
        fc = fw;
        fw = g(w);
      }
    } else {
      w = cx + GOLD * (cx - bx);
      fw = g(w);
    }
    ax = bx;
    bx = cx;
    cx = w;
    fa = fb;
    fb = fc;
    fc = fw;
  }

  const valid =
    ((fb < fc && fb <= fa) || (fb < fa && fb <= fc)) &&
    ((ax < bx && bx < cx) || (cx < bx && bx < ax)) &&
    [ax, bx, cx].every(Number.isFinite);
  if (!valid) {
    // Equivalent to scipy.optimize._recover_from_bracket_error.
    if (fa <= fb && fa <= fc) return { alpha: ax, fval: fa };
    return fb <= fc ? { alpha: bx, fval: fb } : { alpha: cx, fval: fc };
  }

  let a = Math.min(ax, cx);
  let b = Math.max(ax, cx);
  let xMin = bx;
  let w = bx;
  let v = bx;
  let fx = fb;
  let fw = fb;
  let fv = fb;
  let delta = 0;
  let step = 0;
  for (let iter = 0; iter < 500; iter++) {
    const tol1 = tol * Math.abs(xMin) + BRENT_ZEPS;
    const tol2 = 2 * tol1;
    const mid = 0.5 * (a + b);
    if (Math.abs(xMin - mid) < tol2 - 0.5 * (b - a)) break;
    if (Math.abs(delta) <= tol1) {
      delta = xMin >= mid ? a - xMin : b - xMin;
      step = CGOLD * delta;
    } else {
      const tmp1 = (xMin - w) * (fx - fv);
      let tmp2 = (xMin - v) * (fx - fw);
      let p = (xMin - v) * tmp2 - (xMin - w) * tmp1;
      tmp2 = 2 * (tmp2 - tmp1);
      if (tmp2 > 0) p = -p;
      tmp2 = Math.abs(tmp2);
      const oldDelta = delta;
      delta = step;
      if (
        p > tmp2 * (a - xMin) &&
        p < tmp2 * (b - xMin) &&
        Math.abs(p) < Math.abs(0.5 * tmp2 * oldDelta)
      ) {
        step = p / tmp2;
        const u = xMin + step;
        if (u - a < tol2 || b - u < tol2) step = mid - xMin >= 0 ? tol1 : -tol1;
      } else {
        delta = xMin >= mid ? a - xMin : b - xMin;
        step = CGOLD * delta;
      }
    }
    const u = xMin + (Math.abs(step) < tol1 ? (step >= 0 ? tol1 : -tol1) : step);
    const fu = g(u);
    if (fu > fx) {
      if (u < xMin) a = u;
      else b = u;
      if (fu <= fw || w === xMin) {
        v = w;
        w = u;
        fv = fw;
        fw = fu;
      } else if (fu <= fv || v === xMin || v === w) {
        v = u;
        fv = fu;
      }
    } else {
      if (u >= xMin) a = xMin;
      else b = xMin;
      v = w;
      w = xMin;
      xMin = u;
      fv = fw;
      fw = fx;
      fx = fu;
    }
  }
  return { alpha: xMin, fval: fx };
}

/**
 * Unbounded scipy.optimize.minimize(method="Powell") semantics. Priors impose
 * the feasible domain through the objective, not through SciPy bounds.
 * `tol` supplies both xtol and ftol; Brent receives 100 * xtol.
 * `initialSteps` is a Nelder-Mead option; Powell starts with unit directions.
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
  const directions: Float64Array[] = Array.from({ length: n }, (_, i) => {
    const dir = new Float64Array(n);
    dir[i] = 1;
    return dir;
  });
  const previous = x.slice();
  const extrapolated = new Float64Array(n);
  const scratch = new Float64Array(n);
  const lineSearch = (dir: Float64Array): Float64Array => {
    const line = minimizeLine(fn, x, dir, fval, tol * 100, scratch, evalCounter);
    fval = line.fval;
    const displacement = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      displacement[j] = line.alpha * dir[j];
      x[j] += displacement[j];
    }
    return displacement;
  };
  let iterations = 0;
  let converged = false;
  while (iterations < maxIter) {
    const fStart = fval;
    let bigIdx = 0;
    let maxDecrease = 0;
    for (let i = 0; i < n; i++) {
      const fPrev = fval;
      lineSearch(directions[i]);
      if (fPrev - fval > maxDecrease) {
        maxDecrease = fPrev - fval;
        bigIdx = i;
      }
    }
    iterations++;
    if (2 * (fStart - fval) <= tol * (Math.abs(fStart) + Math.abs(fval)) + 1e-20) {
      converged = iterations < maxIter;
      break;
    }
    if (iterations >= maxIter) break;
    const direction = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      direction[j] = x[j] - previous[j];
      previous[j] = x[j];
      extrapolated[j] = x[j] + direction[j];
    }
    evalCounter.count++;
    const fExtrap = safeEval(fn, extrapolated);
    if (fStart > fExtrap) {
      let t = 2 * (fStart + fExtrap - 2 * fval);
      let temp = fStart - fval - maxDecrease;
      t *= temp * temp;
      temp = fStart - fExtrap;
      t -= maxDecrease * temp * temp;
      if (t < 0) {
        const displacement = lineSearch(direction);
        if (displacement.some((value) => value !== 0)) {
          directions[bigIdx] = directions[n - 1];
          directions[n - 1] = displacement;
        }
      }
    }
  }
  return { x, fun: fval, iterations, evaluations: evalCounter.count, converged };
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
