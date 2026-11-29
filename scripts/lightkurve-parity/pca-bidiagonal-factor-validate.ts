/** Source-bound production DGEBD2/DORGBR and native primitive controls. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import {
  pcaBidiagonalFactor,
  pcaBidiagonalOrthogonal,
  pcaGenerateReflector,
  pcaApplyReflector,
} from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-factorization";

const sourcePaths = [
  "apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-factorization.ts",
  "apps/web/src/lib/correctors/pldcorrector/pld-pca-qr.ts",
  "apps/web/src/lib/numerics/blas/blas-dense-row-major.ts",
  "apps/web/src/lib/numerics/blas/blas-dense-column-major.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
  "scripts/lightkurve-parity/centroid-closure-bidiagonal-reference.py",
  "scripts/lightkurve-parity/centroid-closure-bidiagonal-independent.py",
  "scripts/lightkurve-parity/pca-bidiagonal-factor-fixtures.py",
  "scripts/lightkurve-parity/pca-bidiagonal-factor-validate.ts",
  "apps/web/tests/pca-bidiagonal-factorization.test.ts",
  "apps/web/tests/fixtures/pca-bidiagonal-factor-reference.json",
];
const actualPath = ".cache/lightkurve-parity/pca-general-svd/bidiagonal-native-operations.json";
const independentPath =
  ".cache/lightkurve-parity/pca-general-svd/bidiagonal-independent-native.json";
const sha = async (path: string) =>
  createHash("sha256")
    .update(await readFile(path))
    .digest("hex");
const sourceHashes = Object.fromEntries(
  await Promise.all(sourcePaths.map(async (path) => [path, await sha(path)])),
);
const nativeReferenceHashes = Object.fromEntries(
  await Promise.all([actualPath, independentPath].map(async (path) => [path, await sha(path)])),
);
const actual = await Bun.file(actualPath).json(),
  independent = await Bun.file(independentPath).json();
const different = (a: any, b: any): number =>
  Array.isArray(b)
    ? b.reduce((sum: number, value: any, index: number) => sum + different(a[index], value), 0)
    : Number(a !== b);
const digest = (value: any) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const fields = [
  "packed",
  "diagonal",
  "offdiagonal",
  "tauq",
  "taup",
  "leftOrthogonal",
  "rightOrthogonalTranspose",
];
const cases: any[] = [],
  operations: any[] = [],
  failures: any[] = [];
let nativeCompositionsExact = 0;
for (const [family, reference] of [
  ["actual", actual],
  ["independent", independent],
] as const)
  for (const row of reference.cases) {
    const factor = pcaBidiagonalFactor(row.input);
    if (!factor) {
      failures.push({ id: row.id, family, reason: "production-fallback" });
      continue;
    }
    const vector = pcaBidiagonalOrthogonal(factor.packed, factor.tauq, factor.taup);
    const output = { ...factor, ...vector };
    const differenceCounts = Object.fromEntries(
      fields.map((field) => [field, different((output as any)[field], row[field])]),
    );
    const result = {
      id: row.id,
      family,
      shape: [row.input.length, row.input[0].length],
      differenceCounts,
      inputSha256: digest(row.input),
      actualArraySha256: digest(fields.map((field) => (output as any)[field])),
      expectedArraySha256: digest(fields.map((field) => row[field])),
    };
    cases.push(result);
    if (Object.values(differenceCounts).some(Boolean)) failures.push(result);
    if (family === "actual") {
      if (Object.values(row.nativeWholeReductionExact).every(Boolean)) nativeCompositionsExact++;
      else
        failures.push({ id: row.id, reason: "native-composition-does-not-reproduce-whole-DGEBRD" });
      for (const [index, op] of row.operations.entries()) {
        let delta = 0;
        if (op.kind === "reflector") {
          const r = pcaGenerateReflector(op.alpha, op.tail, op.increment === 1);
          delta = different(
            [r.alpha, r.tau, r.tail, r.norm],
            [op.expectedAlpha, op.expectedTau, op.expectedTail, op.expectedNorm],
          );
        } else
          delta = different(pcaApplyReflector(op.initial, op.vector, op.tau, op.side), op.expected);
        const point = {
          id: row.id,
          index,
          kind: op.kind,
          side: op.side,
          n: op.n,
          m: op.m,
          increment: op.increment,
          lda: op.lda,
          different: delta,
        };
        operations.push(point);
        if (delta) failures.push(point);
      }
    }
  }
let exactSignedZeroReflectors = 0;
for (const row of actual.zeroSignReflectors) {
  const result = pcaGenerateReflector(row.alpha, row.tail, row.increment === 1);
  const exact =
    Object.is(result.alpha, row.expectedAlpha) &&
    Object.is(result.tau, row.expectedTau) &&
    result.tail.every((value, index) => Object.is(value, row.expectedTail[index]));
  if (exact) exactSignedZeroReflectors++;
  else failures.push({ kind: "signed-zero-reflector", row, result });
}
for (const [path, hash] of Object.entries({ ...sourceHashes, ...nativeReferenceHashes }))
  if ((await sha(path)) !== hash)
    throw new Error(`Source/reference changed during validation: ${path}`);
const counts = {
  actualCases: actual.cases.length,
  exactActualCases: cases.filter(
    (row) => row.family === "actual" && !Object.values(row.differenceCounts).some(Boolean),
  ).length,
  nativeCompositionsExact,
  independentCases: independent.cases.length,
  exactIndependentCases: cases.filter(
    (row) => row.family === "independent" && !Object.values(row.differenceCounts).some(Boolean),
  ).length,
  nativeReflectorControls: operations.filter((row) => row.kind === "reflector").length,
  exactNativeReflectorControls: operations.filter(
    (row) => row.kind === "reflector" && !row.different,
  ).length,
  nativeApplyControls: operations.filter((row) => row.kind === "apply").length,
  exactNativeApplyControls: operations.filter((row) => row.kind === "apply" && !row.different)
    .length,
  signedZeroReflectors: actual.zeroSignReflectors.length,
  exactSignedZeroReflectors,
};
await Bun.write(
  "docs/lightkurve-pca-bidiagonal-factor-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      comparison:
        "Exact numerical equality of every packed/D/E/tauQ/tauP/Q/P-transpose value; signed zeros numerically equal. Separate signed-zero DLARFG controls use Object.is.",
      implementation:
        "Production pcaBidiagonalFactor/pcaBidiagonalOrthogonal and pcaGenerateReflector/pcaApplyReflector; no whole-SVD or final-flux claim in this kernel receipt",
      sourceHashes,
      nativeReferenceHashes,
      nativeMetadata: { actual: actual.metadata, independent: independent.metadata },
      counts,
      cases,
      operations,
      failures,
    },
    null,
    2,
  ) + "\n",
);
console.log(JSON.stringify({ counts, failures: failures.length }));
if (failures.length) process.exitCode = 1;
