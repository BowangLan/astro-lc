/*! Diagnostic DGESDD composition only, retaining cached native targets. */
import { pcaLqFactorization as lqFactor } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-lq";
import { Matrix } from "../../apps/web/node_modules/ml-matrix";
import { pcaQrFactorization } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-qr";
import { pcaSmallBidiagonalSvd } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd";
import { schurComplementUpdate } from "../../apps/web/src/lib/numerics/blas/blas-schur-complement";
import { fusedMultiplyAdd as fma } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
import {
  pcaApplyReflector as applySmallReflector,
  pcaGenerateReflector as generateReflector,
  pcaBidiagonalFactor as bidiagonalFactor,
} from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-factorization";

export { pcaLqFactorization as lqFactor };

export function applyBidiagonalVectors(
  packed: number[][],
  tauq: number[],
  taup: number[],
  left: number[][],
  right: number[][],
) {
  const m = packed.length,
    n = packed[0].length,
    size = Math.min(m, n),
    upper = m >= n;
  let u = Array.from({ length: m }, (_, i) =>
    Array.from({ length: size }, (_, j) => left[i]?.[j] ?? 0),
  );
  let vt = right.map((row) => Array.from({ length: n }, (_, j) => row[j] ?? 0));
  for (let i = (upper ? size : size - 1) - 1; i >= 0; i--) {
    const start = upper ? i : i + 1,
      vector = [1, ...packed.slice(start + 1).map((row) => row[i])];
    const result = applySmallReflector(
      u.slice(start).map((row) => row.slice()),
      vector,
      tauq[i],
      "L",
    );
    result.forEach((row, j) => (u[start + j] = row));
  }
  for (let i = (upper ? size - 1 : size) - 1; i >= 0; i--) {
    const start = upper ? i + 1 : i,
      vector = [1, ...packed[i].slice(start + 1)];
    const result = applySmallReflector(
      vt.map((row) => row.slice(start)),
      vector,
      taup[i],
      "R",
    );
    result.forEach((row, j) => row.forEach((v, k) => (vt[j][start + k] = v)));
  }
  return { u, vt };
}

export function product(a: number[][], b: number[][]) {
  if (a.length * b[0].length * b.length >= 3072 && a.length >= 8 && b[0].length >= 4)
    return a.map((row) =>
      b[0].map((_, j) => {
        let sum = 0;
        for (let k = 0; k < b.length; k++) sum = fma(row[k], b[k][j], sum);
        return sum;
      }),
    );
  return schurComplementUpdate(
    a,
    b,
    a.map(() => b[0].map(() => 0)),
  ).map((row) => Array.from(row, (v) => -v));
}
export function generalSvd(input: number[][]) {
  const m = input.length,
    n = input[0].length,
    size = Math.min(m, n),
    threshold = Math.floor((size * 11) / 6);
  const route = m >= n && m >= threshold ? "qr" : n > m && n >= threshold ? "lq" : "direct";
  const reduction =
    route === "lq"
      ? lqFactor(input)
      : route === "qr"
        ? pcaQrFactorization(new Matrix(input))
        : null;
  if (route === "qr" && !reduction) throw Error("Unsupported QR domain");
  const triangular = reduction
    ? Array.from({ length: size }, (_, i) =>
        Array.from({ length: size }, (_, j) =>
          route === "lq"
            ? i >= j
              ? reduction.packed[i][j]
              : 0
            : i <= j
              ? reduction.packed[i][j]
              : 0,
        ),
      )
    : input;
  const workspace =
    route !== "direct"
      ? size * size + Math.max(67 * size, 3 * size * size + 7 * size)
      : Math.max(3 * size + 32 * (m + n), 3 * size * size + 7 * size);
  const factor = bidiagonalFactor(triangular),
    leaf = pcaSmallBidiagonalSvd(
      factor.diagonal,
      factor.offdiagonal,
      triangular.length >= triangular[0].length ? "U" : "L",
      {
        leftAlignment: (8 * ((workspace + m * n) % 2)) as 0 | 8,
        rightAlignment: (8 * ((workspace + m * n + m * size) % 2)) as 0 | 8,
        leftLeadingDimension: m,
      },
    );
  if (!leaf) throw Error("Unsupported leaf domain");
  const vectors = applyBidiagonalVectors(
    factor.packed,
    factor.tauq,
    factor.taup,
    leaf.left,
    leaf.rightTranspose,
  );
  let u = vectors.u,
    vt = vectors.vt;
  if (route === "qr") u = product(reduction!.orthogonal.to2DArray(), u);
  if (route === "lq") vt = product(vt, reduction!.orthogonal);
  return { u, s: leaf.diagonal, vt, reduction, route };
}
const diff = (a: any, b: any): number =>
  Array.isArray(a)
    ? a.reduce((s: number, v: any, i: number) => s + diff(v, b[i]), 0)
    : Number(a !== b);
if (import.meta.main && process.argv.includes("--accumulation")) {
  const refs = await Bun.file(
      ".cache/lightkurve-parity/pca-general-svd/independent-accumulation.json",
    ).json(),
    results = [];
  for (const c of refs.cases) {
    const a = applyBidiagonalVectors(c.packed, c.tauq, c.taup, c.leafU, c.leafVt);
    const leaf = pcaSmallBidiagonalSvd(
      c.diagonal,
      c.offdiagonal,
      c.packed.length >= c.packed[0].length ? "U" : "L",
    )!;
    results.push({
      id: c.id,
      u: diff(a.u, c.expectedU),
      vt: diff(a.vt, c.expectedVt),
      leafU: diff(leaf.left, c.leafU),
      leafVt: diff(leaf.rightTranspose, c.leafVt),
    });
  }
  await Bun.write(
    ".cache/lightkurve-parity/pca-general-svd/independent-accumulation-results.json",
    JSON.stringify(results),
  );
  console.log({
    total: results.length,
    failed: results.filter((r) => r.u || r.vt || r.leafU || r.leafVt),
  });
} else if (import.meta.main && process.argv.includes("--independent")) {
  const refs = await Bun.file(".cache/lightkurve-parity/pca-general-svd/independent.json").json(),
    results = [];
  for (const c of refs.cases) {
    const a = generalSvd(c.input);
    results.push({
      id: c.id,
      route: a.route,
      u: diff(a.u, c.expectedU),
      s: diff(a.s, c.expectedS),
      vt: diff(a.vt, c.expectedVt),
      lqPacked: c.route === "lq" ? diff(a.reduction!.packed, c.reduction.packed) : 0,
      lqTau: c.route === "lq" ? diff(a.reduction!.tau, c.reduction.tau) : 0,
      lqQ: c.route === "lq" ? diff(a.reduction!.orthogonal, c.reduction.orthogonal) : 0,
    });
  }
  await Bun.write(
    ".cache/lightkurve-parity/pca-general-svd/independent-results.json",
    JSON.stringify(results),
  );
  console.log({
    total: results.length,
    failed: results.filter((r) => r.u || r.s || r.vt || r.lqPacked || r.lqTau || r.lqQ),
  });
} else if (import.meta.main) {
  const manifest = await Bun.file(".cache/lightkurve-parity/pca-general-svd/manifest.json").json(),
    results = [],
    gemmCases = [];
  for (const row of manifest) {
    const c = await Bun.file(row.path).json();
    const reduction =
      c.route === "lq"
        ? lqFactor(c.input)
        : c.route === "qr"
          ? pcaQrFactorization(new Matrix(c.input))
          : null;
    const triangular = reduction
      ? Array.from({ length: Math.min(...row.shape) }, (_, i) =>
          Array.from({ length: Math.min(...row.shape) }, (_, j) =>
            c.route === "lq"
              ? i >= j
                ? reduction.packed[i][j]
                : 0
              : i <= j
                ? reduction.packed[i][j]
                : 0,
          ),
        )
      : c.input;
    const factor = bidiagonalFactor(triangular),
      leaf = pcaSmallBidiagonalSvd(
        factor.diagonal,
        factor.offdiagonal,
        triangular.length >= triangular[0].length ? "U" : "L",
      )!;
    const vectors = applyBidiagonalVectors(
      factor.packed,
      factor.tauq,
      factor.taup,
      leaf.left,
      leaf.rightTranspose,
    );
    let u = vectors.u,
      vt = vectors.vt;
    if (c.route === "qr") {
      gemmCases.push({
        id: row.id,
        route: c.route,
        left: reduction!.orthogonal.to2DArray(),
        right: u,
        expected: c.expectedU,
      });
      u = product(reduction!.orthogonal.to2DArray(), u);
    }
    if (c.route === "lq") {
      gemmCases.push({
        id: row.id,
        route: c.route,
        left: vt,
        right: reduction!.orthogonal,
        expected: c.expectedVt,
      });
      vt = product(vt, reduction!.orthogonal);
    }
    results.push({
      id: row.id,
      route: c.route,
      shape: row.shape,
      reduction: !reduction
        ? null
        : {
            packed: diff(reduction.packed, c.reduction.packed),
            tau: diff(Array.from(reduction.tau), c.reduction.tau),
            orthogonal: diff(
              c.route === "qr" ? reduction.orthogonal.to2DArray() : reduction.orthogonal,
              c.reduction.orthogonal,
            ),
          },
      bidiagonalPacked: diff(factor.packed, c.bidiagonalPacked),
      s: diff(leaf.diagonal, c.expectedS),
      u: diff(u, c.expectedU),
      vt: diff(vt, c.expectedVt),
    });
  }
  await Bun.write(
    ".cache/lightkurve-parity/pca-general-svd/composition-gemm-inputs.json",
    JSON.stringify({ cases: gemmCases }),
  );
  await Bun.write(
    ".cache/lightkurve-parity/pca-general-svd/composition-results.json",
    JSON.stringify(results),
  );
  console.log(results);
}
