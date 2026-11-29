/*! MINPACK LMDER, QRFAC, QRSOLV, LMPAR and ENORM adapted from SciPy.
 * Copyright (c) 2001-2002 Enthought, Inc., 2003 SciPy Developers.
 * BSD-3-Clause; see SCIPY_LICENSE.
 * https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/optimize/src/minpack.c
 * Astropy Gaussian1D objective/analytic derivative and fitter defaults:
 * Copyright (c) 2011-2026 Astropy Developers. BSD-3-Clause; see ASTROPY_LICENSE.
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/modeling/fitting.py
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/modeling/functional_models.py
 */
import type { Gaussian1dParams } from "./sff-numerics";

const epsilon = Number.EPSILON;
const dwarf = 2.2250738585072014e-308;
const gaussianMinimumStddev = 1.1754943508222875e-38;

function norm(values: ArrayLike<number>, start = 0, length = values.length - start): number {
  const giant = 2 ** 63.5;
  const small = 0.5 / giant;
  const large = giant / length;
  let s1 = 0,
    s2 = 0,
    s3 = 0,
    max1 = 0,
    max3 = 0;
  for (let i = start; i < start + length; i++) {
    const value = Math.abs(values[i]);
    if (value <= small || value >= large) {
      if (value > small) {
        if (value > max1) {
          s1 = 1 + s1 * (max1 / value) ** 2;
          max1 = value;
        } else s1 += (value / max1) ** 2;
      } else if (value > max3) {
        s3 = 1 + s3 * (max3 / value) ** 2;
        max3 = value;
      } else if (value !== 0) s3 += (value / max3) ** 2;
    } else s2 += value * value;
  }
  if (s1 !== 0) return max1 * Math.sqrt(s1 + s2 / max1 / max1);
  if (s2 !== 0)
    return s2 >= max3
      ? Math.sqrt(s2 * (1 + (max3 / s2) * (max3 * s3)))
      : Math.sqrt(max3 * (s2 / max3 + max3 * s3));
  return max3 * Math.sqrt(s3);
}

function qrFactor(
  m: number,
  n: number,
  a: Float64Array,
  permutation: Int32Array,
  diagonal: Float64Array,
  columnNorms: Float64Array,
  work: Float64Array,
) {
  for (let j = 0; j < n; j++) {
    columnNorms[j] = norm(a, j * m, m);
    diagonal[j] = columnNorms[j];
    work[j] = diagonal[j];
    permutation[j] = j;
  }
  for (let j = 0; j < Math.min(m, n); j++) {
    let largest = j;
    for (let k = j; k < n; k++) if (diagonal[k] > diagonal[largest]) largest = k;
    if (largest !== j) {
      for (let i = 0; i < m; i++) {
        const value = a[i + m * j];
        a[i + m * j] = a[i + m * largest];
        a[i + m * largest] = value;
      }
      diagonal[largest] = diagonal[j];
      work[largest] = work[j];
      const p = permutation[j];
      permutation[j] = permutation[largest];
      permutation[largest] = p;
    }
    let magnitude = norm(a, m * j + j, m - j);
    if (magnitude === 0) {
      diagonal[j] = -magnitude;
      continue;
    }
    if (a[j + m * j] < 0) magnitude = -magnitude;
    for (let i = j; i < m; i++) a[i + m * j] /= magnitude;
    a[j + m * j] += 1;
    for (let k = j + 1; k < n; k++) {
      let sum = 0;
      for (let i = j; i < m; i++) sum += a[i + m * j] * a[i + m * k];
      const scale = sum / a[j + m * j];
      for (let i = j; i < m; i++) a[i + m * k] -= scale * a[i + m * j];
      if (diagonal[k] !== 0) {
        const ratio = a[j + m * k] / diagonal[k];
        diagonal[k] *= Math.sqrt(Math.max(0, 1 - ratio * ratio));
        if (0.05 * (diagonal[k] / work[k]) ** 2 <= epsilon) {
          diagonal[k] = norm(a, j + 1 + m * k, m - j - 1);
          work[k] = diagonal[k];
        }
      }
    }
    diagonal[j] = -magnitude;
  }
}

function qrSolve(
  n: number,
  r: Float64Array,
  stride: number,
  permutation: Int32Array,
  diagonal: Float64Array,
  qtb: Float64Array,
  x: Float64Array,
  sdiag: Float64Array,
  work: Float64Array,
) {
  for (let j = 0; j < n; j++) {
    for (let i = j; i < n; i++) r[i + j * stride] = r[j + i * stride];
    x[j] = r[j + j * stride];
    work[j] = qtb[j];
  }
  for (let j = 0; j < n; j++) {
    const p = permutation[j];
    if (diagonal[p] !== 0) {
      for (let k = j; k < n; k++) sdiag[k] = 0;
      sdiag[j] = diagonal[p];
      let qtbpj = 0;
      for (let k = j; k < n; k++) {
        if (sdiag[k] === 0) continue;
        let sine: number, cosine: number;
        if (Math.abs(r[stride * k + k]) < Math.abs(sdiag[k])) {
          const cotangent = r[stride * k + k] / sdiag[k];
          sine = 0.5 / Math.sqrt(0.25 + 0.25 * cotangent ** 2);
          cosine = sine * cotangent;
        } else {
          const tangent = sdiag[k] / r[stride * k + k];
          cosine = 0.5 / Math.sqrt(0.25 + 0.25 * tangent ** 2);
          sine = cosine * tangent;
        }
        r[stride * k + k] *= cosine;
        r[stride * k + k] += sine * sdiag[k];
        const value = cosine * work[k] + sine * qtbpj;
        qtbpj = -sine * work[k] + cosine * qtbpj;
        work[k] = value;
        for (let i = k + 1; i < n; i++) {
          const next = cosine * r[i + stride * k] + sine * sdiag[i];
          sdiag[i] = -sine * r[i + stride * k] + cosine * sdiag[i];
          r[i + stride * k] = next;
        }
      }
    }
    sdiag[j] = r[stride * j + j];
    r[stride * j + j] = x[j];
  }
  let singular = n;
  for (let j = 0; j < n; j++) {
    if (sdiag[j] === 0 && singular === n) singular = j;
    if (singular < n) work[j] = 0;
  }
  for (let j = singular - 1; j >= 0; j--) {
    let sum = 0;
    for (let i = j + 1; i < singular; i++) sum += r[i + j * stride] * work[i];
    work[j] = (work[j] - sum) / sdiag[j];
  }
  for (let j = 0; j < n; j++) x[permutation[j]] = work[j];
}

function lmParameter(
  n: number,
  r: Float64Array,
  stride: number,
  permutation: Int32Array,
  diagonal: Float64Array,
  qtb: Float64Array,
  delta: number,
  par: number,
  x: Float64Array,
  sdiag: Float64Array,
  wa1: Float64Array,
  wa2: Float64Array,
): number {
  let singular = n;
  for (let j = 0; j < n; j++) {
    wa1[j] = qtb[j];
    if (r[j + j * stride] === 0 && singular === n) singular = j;
    if (singular < n) wa1[j] = 0;
  }
  for (let j = singular - 1; j >= 0; j--) {
    wa1[j] /= r[j + j * stride];
    for (let i = 0; i < j; i++) wa1[i] -= r[i + j * stride] * wa1[j];
  }
  for (let j = 0; j < n; j++) x[permutation[j]] = wa1[j];
  for (let j = 0; j < n; j++) wa2[j] = diagonal[j] * x[j];
  let dxnorm = norm(wa2, 0, n);
  let fp = dxnorm - delta;
  if (fp <= 0.1 * delta) return 0;
  let lower = 0;
  if (singular === n) {
    for (let j = 0; j < n; j++) {
      const p = permutation[j];
      wa1[j] = diagonal[p] * (wa2[p] / dxnorm);
    }
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let i = 0; i < j; i++) sum += r[i + j * stride] * wa1[i];
      wa1[j] = (wa1[j] - sum) / r[j + j * stride];
    }
    const magnitude = norm(wa1, 0, n);
    lower = fp / delta / magnitude / magnitude;
  }
  for (let j = 0; j < n; j++) {
    let sum = 0;
    for (let i = 0; i <= j; i++) sum += r[i + j * stride] * qtb[i];
    wa1[j] = sum / diagonal[permutation[j]];
  }
  const gradientNorm = norm(wa1, 0, n);
  let upper = gradientNorm / delta;
  if (upper === 0) upper = dwarf / Math.min(delta, 0.1);
  par = Math.min(Math.max(par, lower), upper);
  if (par === 0) par = gradientNorm / dxnorm;
  for (let iteration = 1; ; iteration++) {
    if (par === 0) par = Math.max(dwarf, upper * 0.001);
    const root = Math.sqrt(par);
    for (let j = 0; j < n; j++) wa1[j] = root * diagonal[j];
    qrSolve(n, r, stride, permutation, wa1, qtb, x, sdiag, wa2);
    for (let j = 0; j < n; j++) wa2[j] = diagonal[j] * x[j];
    dxnorm = norm(wa2, 0, n);
    const previous = fp;
    fp = dxnorm - delta;
    if (
      Math.abs(fp) <= 0.1 * delta ||
      (lower === 0 && fp <= previous && previous < 0) ||
      iteration === 10
    )
      return par;
    for (let j = 0; j < n; j++) {
      const p = permutation[j];
      wa1[j] = diagonal[p] * (wa2[p] / dxnorm);
    }
    for (let j = 0; j < n; j++) {
      wa1[j] /= sdiag[j];
      for (let i = j + 1; i < n; i++) wa1[i] -= r[i + j * stride] * wa1[j];
    }
    const magnitude = norm(wa1, 0, n);
    const correction = fp / delta / magnitude / magnitude;
    if (fp > 0) lower = Math.max(lower, par);
    if (fp < 0) upper = Math.min(upper, par);
    par = Math.max(lower, par + correction);
  }
}

/** The same LMDER path, analytic Jacobian and stopping rules as LevMarLSQFitter. */
export function fitGaussianMinpack(
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  weights: ArrayLike<number> | null | undefined,
  initial: Partial<Gaussian1dParams>,
): Gaussian1dParams {
  const n = 3,
    m = x.length;
  const parameters = Float64Array.from([
    initial.amplitude ?? 100,
    initial.mean ?? 0,
    initial.stddev ?? 0.01,
  ]);
  const result = () => ({
    amplitude: parameters[0],
    mean: parameters[1],
    stddev: Math.max(gaussianMinimumStddev, parameters[2]),
  });
  if (m < n || y.length !== m || (weights && weights.length !== m)) {
    throw new Error("Gaussian fitting requires at least three aligned samples.");
  }
  if (!parameters.every(Number.isFinite))
    throw new Error("Gaussian initial parameters must be finite.");
  for (let i = 0; i < m; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i]) || !Number.isFinite(weights?.[i] ?? 1)) {
      throw new Error("Gaussian fitting requires finite samples and weights.");
    }
  }
  const residual = new Float64Array(m),
    jacobian = new Float64Array(m * n);
  const diag = new Float64Array(n),
    permutation = new Int32Array(n),
    qtf = new Float64Array(n);
  const wa1 = new Float64Array(n),
    wa2 = new Float64Array(n),
    wa3 = new Float64Array(n),
    wa4 = new Float64Array(m);
  const evaluate = (p: Float64Array, values: Float64Array) => {
    const std = Math.max(gaussianMinimumStddev, p[2]);
    for (let i = 0; i < m; i++) {
      const distance = x[i] - p[1];
      const model = p[0] * Math.exp((-0.5 * (distance * distance)) / (std * std));
      values[i] = (weights?.[i] ?? 1) * (model - y[i]);
      if (!Number.isFinite(values[i]))
        throw new Error("Gaussian objective returned a nonfinite value.");
    }
  };
  const derivative = () => {
    const std2 = parameters[2] ** 2,
      std3 = parameters[2] ** 3;
    for (let i = 0; i < m; i++) {
      const distance = x[i] - parameters[1];
      const exponential = Math.exp((-0.5 / std2) * (distance * distance));
      const weight = weights?.[i] ?? 1;
      jacobian[i] = weight * exponential;
      jacobian[i + m] = weight * ((parameters[0] * exponential * distance) / std2);
      jacobian[i + m * 2] = weight * ((parameters[0] * exponential * (distance * distance)) / std3);
    }
  };
  evaluate(parameters, residual);
  let fnorm = norm(residual),
    par = 0,
    iteration = 1,
    evaluations = 1,
    delta = 0,
    xnorm = 0;
  const ftol = 1.49012e-8,
    xtol = 1e-7;
  for (;;) {
    derivative();
    qrFactor(m, n, jacobian, permutation, wa1, wa2, wa3);
    if (iteration === 1) {
      for (let j = 0; j < n; j++) {
        diag[j] = wa2[j] || 1;
        wa3[j] = diag[j] * parameters[j];
      }
      xnorm = norm(wa3);
      delta = 100 * xnorm || 100;
    }
    wa4.set(residual);
    for (let j = 0; j < n; j++) {
      if (jacobian[j + m * j] !== 0) {
        let sum = 0;
        for (let i = j; i < m; i++) sum += jacobian[i + m * j] * wa4[i];
        const scale = -sum / jacobian[j + m * j];
        for (let i = j; i < m; i++) wa4[i] += jacobian[i + m * j] * scale;
      }
      jacobian[j + m * j] = wa1[j];
      qtf[j] = wa4[j];
    }
    let gradientNorm = 0;
    if (fnorm !== 0)
      for (let j = 0; j < n; j++) {
        const p = permutation[j];
        if (wa2[p] !== 0) {
          let sum = 0;
          for (let i = 0; i <= j; i++) sum += jacobian[i + m * j] * (qtf[i] / fnorm);
          gradientNorm = Math.max(gradientNorm, Math.abs(sum / wa2[p]));
        }
      }
    if (gradientNorm <= 0) return result();
    for (let j = 0; j < n; j++) diag[j] = Math.max(diag[j], wa2[j]);
    let ratio: number;
    do {
      par = lmParameter(n, jacobian, m, permutation, diag, qtf, delta, par, wa1, wa2, wa3, wa4);
      for (let j = 0; j < n; j++) {
        wa1[j] = -wa1[j];
        wa2[j] = parameters[j] + wa1[j];
        wa3[j] = diag[j] * wa1[j];
      }
      const pnorm = norm(wa3);
      if (iteration === 1) delta = Math.min(delta, pnorm);
      evaluate(wa2, wa4);
      evaluations++;
      const fnorm1 = norm(wa4);
      const actualReduction = 0.1 * fnorm1 < fnorm ? 1 - (fnorm1 / fnorm) ** 2 : -1;
      wa3.fill(0);
      for (let j = 0; j < n; j++) {
        const step = wa1[permutation[j]];
        for (let i = 0; i <= j; i++) wa3[i] += jacobian[i + m * j] * step;
      }
      const temp1 = norm(wa3) / fnorm,
        temp2 = (Math.sqrt(par) * pnorm) / fnorm;
      const predictedReduction = temp1 * temp1 + (temp2 * temp2) / 0.5;
      const directionalDerivative = -(temp1 * temp1 + temp2 * temp2);
      ratio = predictedReduction !== 0 ? actualReduction / predictedReduction : 0;
      if (ratio <= 0.25) {
        let scale =
          actualReduction < 0
            ? (0.5 * directionalDerivative) / (directionalDerivative + 0.5 * actualReduction)
            : 0.5;
        if (0.1 * fnorm1 >= fnorm || scale < 0.1) scale = 0.1;
        delta = scale * Math.min(delta, pnorm / 0.1);
        par /= scale;
      } else if (par === 0 || ratio >= 0.75) {
        delta = pnorm / 0.5;
        par *= 0.5;
      }
      if (ratio >= 0.0001) {
        parameters.set(wa2);
        for (let j = 0; j < n; j++) wa2[j] = diag[j] * parameters[j];
        residual.set(wa4);
        xnorm = norm(wa2);
        fnorm = fnorm1;
        iteration++;
      }
      if (
        (Math.abs(actualReduction) <= ftol && predictedReduction <= ftol && 0.5 * ratio <= 1) ||
        delta <= xtol * xnorm ||
        evaluations >= 100 ||
        (Math.abs(actualReduction) <= epsilon &&
          predictedReduction <= epsilon &&
          0.5 * ratio <= 1) ||
        delta <= epsilon * xnorm ||
        gradientNorm <= epsilon
      )
        return result();
    } while (ratio < 0.0001);
  }
}
