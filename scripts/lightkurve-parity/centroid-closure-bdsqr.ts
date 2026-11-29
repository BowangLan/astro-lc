/*! Experimental DBDSQR vector path, adapted from LAPACK (BSD-3-Clause).
 * Copyright (c) 1992-2025 The University of Tennessee and The University of
 * Tennessee Research Foundation; The University of California Berkeley;
 * The University of Colorado Denver; and NAG Ltd.
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dbdsqr.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlas2.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasr.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dbdsdc.f
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasdq.f
 * See apps/web/src/lib/correctors/pldcorrector/LAPACK_LICENSE.
 * Native $NEWLAPACK DLARTG scaling and mixed contractions reconstructed from
 * read-only controls; its schedule differs from the legacy Fortran symbols.
 * Diagnostic only: production does not import this module.
 */
import { fusedMultiplyAdd as fma } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
import { pcaTriangularSvd } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd";

const sign = (magnitude: number, value: number) =>
  Math.abs(magnitude) * (value < 0 || Object.is(value, -0) ? -1 : 1);

export function rotation(f: number, g: number) {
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

export function triangularValues(f: number, g: number, h: number) {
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

export function bidiagonalSvd(
  diagonal: ArrayLike<number>,
  offDiagonal: ArrayLike<number>,
  uplo = "U",
  layout: { leftAlignment?: 0 | 8; rightAlignment?: 0 | 8; leftLeadingDimension?: number } = {},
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
        // its strided path. Canonical identity-U columns begin at byte
        // offset n*a*8 from an independently 16-aligned base.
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
      const [c, s, r] = rotation(d[i], e[i]);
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
          ? triangularValues(d[m - 1], e[m - 1], d[m])[0]
          : triangularValues(d[start], e[start], d[start + 1])[0];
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
        const [c, s, r] = rotation(d[i] * cs, e[off]);
        cs = c;
        if (i !== begin) e[direction === 1 ? i - 1 : i] = oldsn * r;
        const t = rotation(oldcs * r, d[next] * s);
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
      let f = (Math.abs(d[begin]) - shift) * (sign(1, d[begin]) + shift / d[begin]);
      let g = e[direction === 1 ? start : m - 1];
      for (let i = begin; i !== end; i += step) {
        const off = direction === 1 ? i : i - 1,
          next = i + step;
        const [cosr, sinr, r] = rotation(f, g);
        if (i !== begin) e[direction === 1 ? i - 1 : i] = r;
        f = fma(cosr, d[i], sinr * e[off]);
        e[off] = fma(cosr, e[off], -sinr * d[i]);
        g = sinr * d[next];
        d[next] *= cosr;
        const [cosl, sinl, rr] = rotation(f, g);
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
export function bidiagonalSmallDivideConquer(
  diagonal: ArrayLike<number>,
  offDiagonal: ArrayLike<number>,
  uplo = "U",
  layout: { leftAlignment?: 0 | 8; rightAlignment?: 0 | 8; leftLeadingDimension?: number } = {},
) {
  const d = Float64Array.from(diagonal),
    e = Float64Array.from(offDiagonal),
    n = d.length;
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
      const [c, s, r] = rotation(d[i], e[i]);
      d[i] = r;
      e[i] = s * d[i + 1];
      d[i + 1] *= c;
      cosine.push(c);
      sine.push(-s);
    }
  }
  const result = bidiagonalSvd(d, e, "U", layout);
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

if (import.meta.main) {
  const reference = await Bun.file(
    ".cache/lightkurve-parity/bdsqr-independent-newlapack-native.json",
  ).json();
  const helpers = { rotation: 0, singular: 0 },
    results: any[] = [];
  const divideConquerResults: any[] = [];
  const different = (a: any, b: any): number =>
    Array.isArray(a)
      ? a.reduce((sum: number, v: any, i: number) => sum + different(v, b[i]), 0)
      : Number(a !== b);
  for (const row of reference.helpers) {
    helpers.rotation += Number(different(rotation(row.f, row.g), row.rotation) > 0);
    helpers.singular += Number(different(triangularValues(row.f, row.g, row.h), row.singular) > 0);
  }
  for (const row of reference.cases) {
    const actual = bidiagonalSvd(row.d, row.e, row.uplo);
    results.push({
      id: row.id,
      diagonalDifferent: different(actual.diagonal, row.expected.diagonal),
      leftDifferent: different(actual.left, row.expected.left),
      rightDifferent: different(actual.rightTranspose, row.expected.rightTranspose),
      iterations: actual.iterations,
    });
    if (row.expectedSmallDivideConquer) {
      const actualDc = bidiagonalSmallDivideConquer(row.d, row.e, row.uplo);
      divideConquerResults.push({
        id: row.id,
        diagonalDifferent: different(actualDc.diagonal, row.expectedSmallDivideConquer.diagonal),
        leftDifferent: different(actualDc.left, row.expectedSmallDivideConquer.left),
        rightDifferent: different(
          actualDc.rightTranspose,
          row.expectedSmallDivideConquer.rightTranspose,
        ),
      });
    }
  }
  await Bun.write(
    ".cache/lightkurve-parity/bdsqr-independent-results.json",
    JSON.stringify({ helpers, results, divideConquerResults }, null, 2),
  );
  console.log(
    JSON.stringify({
      helpers,
      cases: results.length,
      exact: results.filter((r) => !r.diagonalDifferent && !r.leftDifferent && !r.rightDifferent)
        .length,
      smallDivideConquerCases: divideConquerResults.length,
      smallDivideConquerExact: divideConquerResults.filter(
        (r) => !r.diagonalDifferent && !r.leftDifferent && !r.rightDifferent,
      ).length,
      best: results
        .slice()
        .sort((a, b) => a.diagonalDifferent - b.diagonalDifferent)
        .slice(0, 8),
    }),
  );
}
