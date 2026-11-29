/*! Small bidiagonal SVD adapted from LAPACK, BSD-3-Clause; see LAPACK_LICENSE.
 * Copyright (c) 1992-2025 The University of Tennessee and The University of
 * Tennessee Research Foundation; The University of California Berkeley;
 * The University of Colorado Denver; and NAG Ltd.
 * DBDSQR, DBDSDC, DLASDQ, DLAS2, DLASV2 and DLASR sources pinned to 3.12.1:
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dbdsqr.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dbdsdc.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasdq.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlas2.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasv2.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasr.f
 * DLARTG follows the earlier scaling algorithm used by the pinned native oracle:
 * https://github.com/Reference-LAPACK/lapack/blob/77a0ceb6c9a3c757e7039027f1f324e2811e6ee0/SRC/dlartg.f
 * Mixed FMA contractions and canonical packed DROT scheduling are original
 * reconstructions validated against Accelerate's $NEWLAPACK reference path.
 * Reference packed storage describes arithmetic; JavaScript buffer addresses
 * never select a branch. No captured values or native code are embedded here.
 */
import { fusedMultiplyAdd } from "../../numerics/ieee754/ieee754-arithmetic";
const fma = fusedMultiplyAdd;

export type PcaBidiagonalSvdResult = {
  diagonal: number[];
  left: number[][];
  rightTranspose: number[][];
  info: number;
};

/** Logical reference-ABI storage, independent of JavaScript buffer addresses. */
export type PcaBidiagonalLayout = {
  leftAlignment?: 0 | 8;
  rightAlignment?: 0 | 8;
  leftLeadingDimension?: number;
};

const copySign = (magnitude: number, sign: number) =>
  Math.abs(magnitude) * (sign < 0 || Object.is(sign, -0) ? -1 : 1);

/** Signed singular values and rotations of [f,g;0,h], following DLASV2. */
export function pcaTriangularSvd(f: number, g: number, h: number) {
  let ft = f,
    fa = Math.abs(f),
    ht = h,
    ha = Math.abs(h),
    maximum = 1;
  const swap = ha > fa;
  if (swap) {
    maximum = 3;
    [ft, ht] = [ht, ft];
    [fa, ha] = [ha, fa];
  }
  const gt = g,
    ga = Math.abs(g);
  let minimumSingular = 0,
    maximumSingular = 0,
    leftCosine = 0,
    rightCosine = 0,
    leftSine = 0,
    rightSine = 0;
  if (ga === 0) {
    minimumSingular = ha;
    maximumSingular = fa;
    leftCosine = rightCosine = 1;
  } else {
    let normal = true;
    if (ga > fa) {
      maximum = 2;
      if (fa / ga < Number.EPSILON / 2) {
        normal = false;
        maximumSingular = ga;
        minimumSingular = ha > 1 ? fa / (ga / ha) : (fa / ga) * ha;
        leftCosine = 1;
        leftSine = ht / gt;
        rightSine = 1;
        rightCosine = ft / gt;
      }
    }
    if (normal) {
      const difference = fa - ha;
      let relativeDifference = difference === fa ? 1 : difference / fa;
      const ratio = gt / ft;
      let rotation = 2 - relativeDifference;
      const square = ratio * ratio;
      const sumNorm = Math.sqrt(rotation * rotation + square);
      const differenceNorm =
        relativeDifference === 0
          ? Math.abs(ratio)
          : Math.sqrt(fusedMultiplyAdd(relativeDifference, relativeDifference, square));
      const average = 0.5 * (sumNorm + differenceNorm);
      minimumSingular = ha / average;
      maximumSingular = fa * average;
      if (square === 0) {
        rotation =
          relativeDifference === 0
            ? copySign(2, ft) * copySign(1, gt)
            : gt / copySign(difference, ft) + ratio / rotation;
      } else {
        rotation =
          (ratio / (sumNorm + rotation) + ratio / (differenceNorm + relativeDifference)) *
          (1 + average);
      }
      relativeDifference = Math.sqrt(fusedMultiplyAdd(rotation, rotation, 4));
      rightCosine = 2 / relativeDifference;
      rightSine = rotation / relativeDifference;
      leftCosine = fusedMultiplyAdd(rightSine, ratio, rightCosine) / average;
      leftSine = ((ht / ft) * rightSine) / average;
    }
  }
  const [csl, snl, csr, snr] = swap
    ? [rightSine, rightCosine, leftSine, leftCosine]
    : [leftCosine, leftSine, rightCosine, rightSine];
  const sign =
    maximum === 1
      ? copySign(1, csr) * copySign(1, csl) * copySign(1, f)
      : maximum === 2
        ? copySign(1, snr) * copySign(1, csl) * copySign(1, g)
        : copySign(1, snr) * copySign(1, snl) * copySign(1, h);
  maximumSingular = copySign(maximumSingular, sign);
  minimumSingular = copySign(minimumSingular, sign * copySign(1, f) * copySign(1, h));
  return { minimumSingular, maximumSingular, csl, snl, csr, snr };
}

export function pcaBidiagonalRotation(f: number, g: number) {
  if (g === 0) return [1, 0, f];
  if (f === 0) return [0, 1, g];
  let fs = f,
    gs = g,
    scale = Math.max(Math.abs(fs), Math.abs(gs)),
    count = 0;
  const tiny = 2 ** -484,
    huge = 2 ** 484;
  if (scale >= huge) {
    do {
      count++;
      fs *= tiny;
      gs *= tiny;
      scale = Math.max(Math.abs(fs), Math.abs(gs));
    } while (scale >= huge);
  } else if (scale <= tiny) {
    do {
      count--;
      fs *= huge;
      gs *= huge;
      scale = Math.max(Math.abs(fs), Math.abs(gs));
    } while (scale <= tiny);
  }
  let r = Math.sqrt(fs * fs + gs * gs),
    c = fs / r,
    s = gs / r;
  for (; count > 0; count--) r *= huge;
  for (; count < 0; count++) r *= tiny;
  if (Math.abs(f) > Math.abs(g) && c < 0) {
    c = -c;
    s = -s;
    r = -r;
  }
  return [c, s, r];
}

export function pcaTriangularSingularValues(f: number, g: number, h: number) {
  const fa = Math.abs(f),
    ga = Math.abs(g),
    ha = Math.abs(h);
  const mn = Math.min(fa, ha),
    mx = Math.max(fa, ha);
  if (mn === 0) {
    if (mx === 0) return [0, ga];
    const hi = Math.max(mx, ga),
      ratio = Math.min(mx, ga) / hi;
    return [0, hi * Math.sqrt(ratio * ratio + 1)];
  }
  if (ga < mx) {
    const as = 1 + mn / mx,
      at = (mx - mn) / mx,
      au = (ga / mx) ** 2;
    const c = 2 / (Math.sqrt(fma(as, as, au)) + Math.sqrt(fma(at, at, au)));
    return [mn * c, mx / c];
  }
  const au = mx / ga;
  if (au === 0) return [(mn * mx) / ga, ga];
  const as = (1 + mn / mx) * au,
    at = ((mx - mn) / mx) * au;
  const c = 1 / (Math.sqrt(as * as + 1) + Math.sqrt(at * at + 1));
  const small = mn * c * au;
  return [small + small, ga / (c + c)];
}

const identity = (n: number) =>
  Array.from({ length: n }, (_, i) => Float64Array.from({ length: n }, (_, j) => Number(i === j)));

export function pcaBidiagonalQrSvd(
  diagonal: ArrayLike<number>,
  offDiagonal: ArrayLike<number>,
  uplo = "U",
  layout: PcaBidiagonalLayout = {},
) {
  const d = Float64Array.from(diagonal),
    e = Float64Array.from(offDiagonal),
    n = d.length;
  const u = identity(n),
    vt = identity(n);
  const epsilon = Number.EPSILON / 2;
  const tolerance = Math.max(10, Math.min(100, epsilon ** -0.125)) * epsilon;
  const apply = (
    matrix: Float64Array[],
    start: number,
    cosine: number[],
    sine: number[],
    side: "L" | "R",
    forward: boolean,
    drot = false,
  ) => {
    const indices = Array.from({ length: cosine.length }, (_, i) =>
      forward ? i : cosine.length - 1 - i,
    );
    for (const i of indices) {
      const c = cosine[i],
        s = sine[i],
        a = start + i,
        b = a + 1;
      if (c === 1 && s === 0) continue;
      for (let j = 0; j < n; j++) {
        const first = side === "L" ? matrix[a][j] : matrix[j][a];
        const second = side === "L" ? matrix[b][j] : matrix[j][b];
        // Native DROT contracts the second product for contiguous vector
        // pairs, the first for the final scalar, and a different product in
        // its strided path. The reference base alignment and leading
        // dimension determine whether a one-value prefix leaves a scalar
        // tail. VT's strided path is invariant across both base alignments.
        const prefix =
          ((layout.leftAlignment ?? 0) / 8 + (layout.leftLeadingDimension ?? n) * a) % 2;
        const finalScalar = drot && side === "R" && (n - prefix) % 2 === 1 && j === n - 1;
        const x =
          drot && (side === "L" || finalScalar)
            ? fma(c, first, s * second)
            : fma(s, second, c * first);
        const y = drot && !finalScalar ? fma(-s, first, c * second) : fma(c, second, -s * first);
        if (side === "L") {
          matrix[a][j] = x;
          matrix[b][j] = y;
        } else {
          matrix[j][a] = x;
          matrix[j][b] = y;
        }
      }
    }
  };
  if (uplo === "L") {
    const cosine: number[] = [],
      sine: number[] = [];
    for (let i = 0; i < n - 1; i++) {
      const [c, s, r] = pcaBidiagonalRotation(d[i], e[i]);
      d[i] = r;
      e[i] = s * d[i + 1];
      d[i + 1] *= c;
      cosine.push(c);
      sine.push(s);
    }
    apply(u, 0, cosine, sine, "R", true);
  }
  let smallest = Math.abs(d[0]),
    mu = smallest;
  if (smallest !== 0)
    for (let i = 1; i < n; i++) {
      mu = Math.abs(d[i]) * (mu / (mu + Math.abs(e[i - 1])));
      smallest = Math.min(smallest, mu);
      if (smallest === 0) break;
    }
  const threshold = Math.max(tolerance * (smallest / Math.sqrt(n)), 6 * (n * (n * 2 ** -1022)));
  let m = n - 1,
    oldStart = -2,
    oldEnd = -2,
    direction = 0,
    iterations = 0,
    iterationRemainder = -1,
    iterationGroups = 0;
  outer: while (m > 0) {
    iterations++;
    if (iterationRemainder >= n) {
      iterationRemainder -= n;
      if (++iterationGroups >= 6 * n)
        return {
          diagonal: Array.from(d),
          left: u.map((row) => Array.from(row)),
          rightTranspose: vt.map((row) => Array.from(row)),
          info: Array.from(e).filter((value) => value !== 0).length,
          iterations,
        };
    }
    let maximum = Math.abs(d[m]),
      split = -1;
    for (let i = m - 1; i >= 0; i--) {
      if (Math.abs(e[i]) <= threshold) {
        split = i;
        e[i] = 0;
        break;
      }
      maximum = Math.max(maximum, Math.abs(d[i]), Math.abs(e[i]));
    }
    if (split === m - 1) {
      m--;
      continue;
    }
    const start = split + 1;
    if (start === m - 1) {
      const t = pcaTriangularSvd(d[m - 1], e[m - 1], d[m]);
      d[m - 1] = t.maximumSingular;
      e[m - 1] = 0;
      d[m] = t.minimumSingular;
      apply(vt, m - 1, [t.csr], [t.snr], "L", true, true);
      apply(u, m - 1, [t.csl], [t.snl], "R", true, true);
      m -= 2;
      continue;
    }
    if (start > oldEnd || m < oldStart) direction = Math.abs(d[start]) >= Math.abs(d[m]) ? 1 : 2;
    let minimum = 0;
    if (direction === 1) {
      if (Math.abs(e[m - 1]) <= tolerance * Math.abs(d[m])) {
        e[m - 1] = 0;
        continue;
      }
      mu = Math.abs(d[start]);
      minimum = mu;
      for (let i = start; i < m; i++) {
        if (Math.abs(e[i]) <= tolerance * mu) {
          e[i] = 0;
          continue outer;
        }
        mu = Math.abs(d[i + 1]) * (mu / (mu + Math.abs(e[i])));
        minimum = Math.min(minimum, mu);
      }
    } else {
      if (Math.abs(e[start]) <= tolerance * Math.abs(d[start])) {
        e[start] = 0;
        continue;
      }
      mu = Math.abs(d[m]);
      minimum = mu;
      for (let i = m - 1; i >= start; i--) {
        if (Math.abs(e[i]) <= tolerance * mu) {
          e[i] = 0;
          continue outer;
        }
        mu = Math.abs(d[i]) * (mu / (mu + Math.abs(e[i])));
        minimum = Math.min(minimum, mu);
      }
    }
    oldStart = start;
    oldEnd = m;
    let shift = 0;
    if (n * tolerance * (minimum / maximum) > Math.max(epsilon, 0.01 * tolerance)) {
      const sll = Math.abs(direction === 1 ? d[start] : d[m]);
      shift =
        direction === 1
          ? pcaTriangularSingularValues(d[m - 1], e[m - 1], d[m])[0]
          : pcaTriangularSingularValues(d[start], e[start], d[start + 1])[0];
      if (sll > 0 && (shift / sll) ** 2 < epsilon) shift = 0;
    }
    iterationRemainder += m - start;
    const cr: number[] = [],
      sr: number[] = [],
      cl: number[] = [],
      sl: number[] = [];
    if (shift === 0) {
      let cs = 1,
        oldcs = 1,
        oldsn = 0;
      const begin = direction === 1 ? start : m,
        end = direction === 1 ? m : start,
        step = direction === 1 ? 1 : -1;
      for (let i = begin; i !== end; i += step) {
        const off = direction === 1 ? i : i - 1,
          next = i + step;
        const [c, s, r] = pcaBidiagonalRotation(d[i] * cs, e[off]);
        cs = c;
        if (i !== begin) e[direction === 1 ? i - 1 : i] = oldsn * r;
        const t = pcaBidiagonalRotation(oldcs * r, d[next] * s);
        oldcs = t[0];
        oldsn = t[1];
        d[i] = t[2];
        const j = direction === 1 ? i - start : i - start - 1;
        cr[j] = cs;
        sr[j] = direction === 1 ? s : -s;
        cl[j] = oldcs;
        sl[j] = direction === 1 ? oldsn : -oldsn;
      }
      const finish = direction === 1 ? m : start,
        h = d[finish] * cs;
      d[finish] = h * oldcs;
      e[direction === 1 ? m - 1 : start] = h * oldsn;
    } else {
      const begin = direction === 1 ? start : m,
        end = direction === 1 ? m : start,
        step = direction === 1 ? 1 : -1;
      let f = (Math.abs(d[begin]) - shift) * (copySign(1, d[begin]) + shift / d[begin]);
      let g = e[direction === 1 ? start : m - 1];
      for (let i = begin; i !== end; i += step) {
        const off = direction === 1 ? i : i - 1,
          next = i + step;
        const [cosr, sinr, r] = pcaBidiagonalRotation(f, g);
        if (i !== begin) e[direction === 1 ? i - 1 : i] = r;
        f = fma(cosr, d[i], sinr * e[off]);
        e[off] = fma(cosr, e[off], -sinr * d[i]);
        g = sinr * d[next];
        d[next] *= cosr;
        const [cosl, sinl, rr] = pcaBidiagonalRotation(f, g);
        d[i] = rr;
        f = fma(cosl, e[off], sinl * d[next]);
        d[next] = fma(cosl, d[next], -sinl * e[off]);
        if (next !== end) {
          const oi = direction === 1 ? i + 1 : i - 2;
          g = sinl * e[oi];
          e[oi] *= cosl;
        }
        const j = direction === 1 ? i - start : i - start - 1;
        cr[j] = cosr;
        sr[j] = direction === 1 ? sinr : -sinr;
        cl[j] = cosl;
        sl[j] = direction === 1 ? sinl : -sinl;
      }
      e[direction === 1 ? m - 1 : start] = f;
    }
    const forward = direction === 1;
    apply(vt, start, forward ? cr : cl, forward ? sr : sl, "L", forward);
    apply(u, start, forward ? cl : cr, forward ? sl : sr, "R", forward);
    if (Math.abs(e[forward ? m - 1 : start]) <= threshold) e[forward ? m - 1 : start] = 0;
  }
  for (let i = 0; i < n; i++) {
    if (d[i] === 0) d[i] = 0;
    if (d[i] < 0) {
      d[i] = -d[i];
      for (let j = 0; j < n; j++) vt[i][j] = -vt[i][j];
    }
  }
  for (let i = 0; i < n - 1; i++) {
    let index = 0,
      minimum = d[0];
    for (let j = 1; j < n - i; j++)
      if (d[j] <= minimum) {
        index = j;
        minimum = d[j];
      }
    const last = n - 1 - i;
    if (index !== last) {
      d[index] = d[last];
      d[last] = minimum;
      [vt[index], vt[last]] = [vt[last], vt[index]];
      for (let j = 0; j < n; j++) [u[j][index], u[j][last]] = [u[j][last], u[j][index]];
    }
  }
  return {
    diagonal: Array.from(d),
    left: u.map((row) => Array.from(row)),
    rightTranspose: vt.map((row) => Array.from(row)),
    info: 0,
    iterations,
  };
}

/** DBDSDC's N <= SMLSIZ=25 vector leaf, including DLASDQ's intermediate sort. */
function smallDivideConquer(
  diagonal: ArrayLike<number>,
  offDiagonal: ArrayLike<number>,
  uplo = "U",
  layout: PcaBidiagonalLayout = {},
) {
  const d = Float64Array.from(diagonal),
    e = Float64Array.from(offDiagonal),
    n = d.length;
  // Native scalar SIGN lowering treats -0 as nonnegative in this branch.
  if (n === 1)
    return {
      diagonal: [Math.abs(d[0])],
      left: [[d[0] < 0 ? -1 : 1]],
      rightTranspose: [[1]],
      info: 0,
      iterations: 0,
    };
  const cosine: number[] = [],
    sine: number[] = [];
  if (uplo === "L") {
    for (let i = 0; i < n - 1; i++) {
      const [c, s, r] = pcaBidiagonalRotation(d[i], e[i]);
      d[i] = r;
      e[i] = s * d[i + 1];
      d[i + 1] *= c;
      cosine.push(c);
      sine.push(-s);
    }
  }
  const result = pcaBidiagonalQrSvd(d, e, "U", layout);
  const swap = (i: number, j: number) => {
    [result.diagonal[i], result.diagonal[j]] = [result.diagonal[j], result.diagonal[i]];
    [result.rightTranspose[i], result.rightTranspose[j]] = [
      result.rightTranspose[j],
      result.rightTranspose[i],
    ];
    for (let row = 0; row < n; row++)
      [result.left[row][i], result.left[row][j]] = [result.left[row][j], result.left[row][i]];
  };
  for (let i = 0; i < n; i++) {
    let index = i;
    for (let j = i + 1; j < n; j++) if (result.diagonal[j] < result.diagonal[index]) index = j;
    if (index !== i) swap(i, index);
  }
  for (let i = 0; i < n - 1; i++) {
    let index = i;
    for (let j = i + 1; j < n; j++) if (result.diagonal[j] > result.diagonal[index]) index = j;
    if (index !== i) swap(i, index);
  }
  if (uplo === "L") {
    for (let i = n - 2; i >= 0; i--)
      for (let j = 0; j < n; j++) {
        const first = result.left[i][j],
          second = result.left[i + 1][j],
          c = cosine[i],
          s = sine[i];
        result.left[i][j] = fma(s, second, c * first);
        result.left[i + 1][j] = fma(c, second, -s * first);
      }
  }
  return result;
}

/** DBDSDC's canonical identity-vector leaf for moderate inputs of order <=25.
 * Unsupported dimensions or exponent ranges return null for the caller's
 * established SVD fallback. Convergence status is retained in result.info.
 */
export function pcaSmallBidiagonalSvd(
  diagonal: ArrayLike<number>,
  offDiagonal: ArrayLike<number>,
  uplo: "U" | "L" = "U",
  layout: PcaBidiagonalLayout = {},
): PcaBidiagonalSvdResult | null {
  const n = diagonal.length;
  if (n < 1 || n > 25 || offDiagonal.length !== n - 1) return null;
  if (![0, 8].includes(layout.leftAlignment ?? 0) || ![0, 8].includes(layout.rightAlignment ?? 0))
    return null;
  const ldu = layout.leftLeadingDimension ?? n;
  if (!Number.isInteger(ldu) || ldu < n || ldu > 0x7fffffff) return null;
  for (const values of [diagonal, offDiagonal])
    for (let i = 0; i < values.length; i++) {
      const magnitude = Math.abs(values[i]);
      if (
        !Number.isFinite(magnitude) ||
        (magnitude !== 0 && (magnitude < 2 ** -400 || magnitude > 2 ** 400))
      )
        return null;
    }
  const result = smallDivideConquer(diagonal, offDiagonal, uplo, layout);
  return {
    diagonal: result.diagonal,
    left: result.left,
    rightTranspose: result.rightTranspose,
    info: result.info,
  };
}
