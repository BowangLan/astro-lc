import { pcaTriangularSvd } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd";
/** Two-column DGESDD challenge, adapted from LAPACK DLASV2 (BSD-3-Clause).
 * https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlasv2.f
 * Diagnostic only; no application numerics are changed.
 */
import {
  pcaQrFactorization,
  pcaReflectorNorm,
} from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-qr";
import { pcaSingularValueDecomposition } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-svd";
import { lightkurveApplicationSourceHashes } from "./parity-application-sources";
import { Matrix } from "../../apps/web/node_modules/ml-matrix";
import { fusedMultiplyAdd as fma } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
const sign = (a: number, b: number) => Math.abs(a) * (b < 0 || Object.is(b, -0) ? -1 : 1);
export function lasv2(f: number, g: number, h: number, mask = 0) {
  let ft = f,
    fa = Math.abs(f),
    ht = h,
    ha = Math.abs(h),
    pmax = 1;
  const swap = ha > fa;
  if (swap) {
    pmax = 3;
    [ft, ht] = [ht, ft];
    [fa, ha] = [ha, fa];
  }
  const gt = g,
    ga = Math.abs(g);
  let ssmin = 0,
    ssmax = 0,
    clt = 0,
    crt = 0,
    slt = 0,
    srt = 0;
  if (ga === 0) {
    ssmin = ha;
    ssmax = fa;
    clt = 1;
    crt = 1;
  } else {
    let gasmal = true;
    if (ga > fa) {
      pmax = 2;
      if (fa / ga < Number.EPSILON / 2) {
        gasmal = false;
        ssmax = ga;
        ssmin = ha > 1 ? fa / (ga / ha) : (fa / ga) * ha;
        clt = 1;
        slt = ht / gt;
        srt = 1;
        crt = ft / gt;
      }
    }
    if (gasmal) {
      const d = fa - ha;
      let l = d === fa ? 1 : d / fa;
      const m = gt / ft;
      let t = 2 - l;
      const mm = m * m,
        tt = t * t;
      const s = Math.sqrt(mask & 1 ? (mask & 16 ? fma(m, m, tt) : fma(t, t, mm)) : tt + mm);
      const r =
        l === 0
          ? Math.abs(m)
          : Math.sqrt(mask & 2 ? (mask & 32 ? fma(m, m, l * l) : fma(l, l, mm)) : l * l + mm);
      const a = 0.5 * (s + r);
      ssmin = ha / a;
      ssmax = fa * a;
      if (mm === 0) t = l === 0 ? sign(2, ft) * sign(1, gt) : gt / sign(d, ft) + m / t;
      else t = (m / (s + t) + m / (r + l)) * (1 + a);
      l = Math.sqrt(mask & 4 ? fma(t, t, 4) : t * t + 4);
      crt = 2 / l;
      srt = t / l;
      clt = (mask & 8 ? fma(srt, m, crt) : crt + srt * m) / a;
      slt = ((ht / ft) * srt) / a;
    }
  }
  const [csl, snl, csr, snr] = swap ? [srt, crt, slt, clt] : [clt, slt, crt, srt];
  const tsign =
    pmax === 1
      ? sign(1, csr) * sign(1, csl) * sign(1, f)
      : pmax === 2
        ? sign(1, snr) * sign(1, csl) * sign(1, g)
        : sign(1, snr) * sign(1, snl) * sign(1, h);
  ssmax = sign(ssmax, tsign);
  ssmin = sign(ssmin, tsign * sign(1, f) * sign(1, h));
  return [ssmin, ssmax, snr, csr, snl, csl];
}
const file = ".cache/lightkurve-parity/pld-two-column-svd/native.json",
  data = await Bun.file(file).json();
const exact = (a: number[], b: number[]) =>
  a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
const variants = [];
for (let mask = 0; mask < 64; mask++) {
  const rows = data.triangles.map((r: any) => exact(lasv2(r.f, r.g, r.h, mask), r.expected));
  const real = data.cases.map((r: any) =>
    exact(lasv2(r.r[0][0], r.r[0][1], r.r[1][1], mask), r.lasv2),
  );
  variants.push({
    mask,
    randomExact: rows.filter(Boolean).length,
    realExact: real.filter(Boolean).length,
  });
}
variants.sort((a, b) => b.randomExact - a.randomExact || b.realExact - a.realExact);
const cases = [];
for (const fixture of data.cases) {
  const factor = pcaQrFactorization(new Matrix(fixture.a)),
    q = factor.orthogonal.to2DArray(),
    r = [
      [factor.packed[0][0], factor.packed[0][1]],
      [0, factor.packed[1][1]],
    ];
  const [smin, smax, snr, csr, snl, csl] = lasv2(r[0][0], r[0][1], r[1][1], variants[0].mask);
  const leafU = [
      [csl, -snl],
      [snl, csl],
    ],
    leafV = [
      [csr * sign(1, smax), snr * sign(1, smax)],
      [-snr * sign(1, smin), csr * sign(1, smin)],
    ];
  const u = q.map((row: number[], index: number) =>
    index >= q.length - (q.length % 4)
      ? [fma(row[1], snl, row[0] * csl), fma(row[1], csl, row[0] * -snl)]
      : [row[0] * csl + row[1] * snl, row[0] * -snl + row[1] * csl],
  );
  cases.push({
    id: fixture.id,
    qExact: exact(q.flat(), fixture.q.flat()),
    rExact: exact(r.flat(), fixture.r.flat()),
    leafExact: exact(leafU.flat(), fixture.leafU.flat()),
    uExact: exact(u.flat(), fixture.u.flat()),
    sExact: exact([Math.abs(smax), Math.abs(smin)], fixture.s),
    vExact: exact(leafV.flat(), fixture.vt.flat()),
    uDifferent: u.flat().filter((v: number, i: number) => !Object.is(v, fixture.u.flat()[i]))
      .length,
  });
}
await Bun.write(
  ".cache/lightkurve-parity/pld-two-column-svd/results.json",
  JSON.stringify({ variants, cases }, null, 2) + "\n",
);
console.log("variants", variants.slice(0, 6));
console.log("cases", cases);

const productionCases = data.cases.map((fixture: any) => {
  const f = pcaSingularValueDecomposition(new Matrix(fixture.a));
  return {
    id: fixture.id,
    uExact: exact(f.leftSingularVectors.to2DArray().flat(), fixture.u.flat()),
    sExact: exact(f.diagonal, fixture.s),
    vExact: exact(f.rightSingularVectors.transpose().to2DArray().flat(), fixture.vt.flat()),
  };
});
const productionLeaf = data.triangles.map((fixture: any, index: number) => {
  const x = pcaTriangularSvd(fixture.f, fixture.g, fixture.h);
  return {
    index,
    exact: exact(
      [x.minimumSingular, x.maximumSingular, x.snr, x.csr, x.snl, x.csl],
      fixture.expected,
    ),
  };
});
const normReferencePath = ".cache/lightkurve-parity/pca-norm-native-independent.json";
const productionNorms = (await Bun.file(normReferencePath).json()).map((fixture: any) => ({
  id: fixture.id,
  length: fixture.values.length,
  exact: Object.is(pcaReflectorNorm(Float64Array.from(fixture.values)), fixture.expected),
}));
await Bun.write(
  "docs/lightkurve-pld-two-column-svd-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      metadata: {
        applicationSourceHashes: await lightkurveApplicationSourceHashes(),
        generatorSha256: Bun.CryptoHasher.hash(
          "sha256",
          await Bun.file(import.meta.path).arrayBuffer(),
          "hex",
        ),
        nativeGeneratorSha256: data.generatorSha256,
        nativeInputsSha256: Bun.CryptoHasher.hash(
          "sha256",
          await Bun.file(file).arrayBuffer(),
          "hex",
        ),
        independentNormInputsSha256: Bun.CryptoHasher.hash(
          "sha256",
          await Bun.file(normReferencePath).arrayBuffer(),
          "hex",
        ),
      },
      comparison:
        "Object.is per binary64 value. Production helper compared with native DGESDD, including all4actual two-column first-stage inputs and independent shapes/distributions.",
      productionCases,
      productionLeaf,
      productionNorms,
      candidateContractionVariants: variants,
    },
    null,
    2,
  ) + "\n",
);
console.log(
  "production decomposition",
  productionCases.filter((c: any) => c.uExact && c.sExact && c.vExact).length,
  "/",
  productionCases.length,
  "leaf",
  productionLeaf.filter((c: any) => c.exact).length,
  "/",
  productionLeaf.length,
  "norms",
  productionNorms.filter((row: any) => row.exact).length,
  "/",
  productionNorms.length,
);
if (
  productionCases.some((c: any) => !c.uExact || !c.sExact || !c.vExact) ||
  productionLeaf.some((c: any) => !c.exact) ||
  productionNorms.some((c: any) => !c.exact)
)
  process.exitCode = 1;
