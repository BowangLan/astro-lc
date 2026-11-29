/** Exact same-input PCA factor controls and exhaustive declared-case branch audit. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { Matrix, LuDecomposition, QrDecomposition } from "../../apps/web/node_modules/ml-matrix";
import { permutedLower } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca";
import {
  pcaOrthogonalMatrix,
  pcaQrFactorization,
  pcaReflectorNorm as reflectorNorm,
} from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-qr";

const qrSource = "apps/web/src/lib/correctors/pldcorrector/pld-pca-qr.ts";
const sourcePaths = [
  "apps/web/src/lib/correctors/pldcorrector/pld-pca.ts",
  qrSource,
  "apps/web/src/lib/numerics/blas/blas-dense-row-major.ts",
  "apps/web/src/lib/numerics/blas/blas-dense-column-major.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
  "scripts/lightkurve-parity/pca-factor-closure.ts",
  "scripts/lightkurve-parity/centroid-closure-pca-factor-native.py",
  "scripts/lightkurve-parity/centroid-closure-pca-qr-native.py",
  "scripts/lightkurve-parity/centroid-closure-pca-qr-steps.py",
  "scripts/lightkurve-parity/centroid-closure-pca-norm-native.py",
];
const hash = async (path: string) =>
  createHash("sha256")
    .update(await readFile(path))
    .digest("hex");
const applicationSourceHashes = Object.fromEntries(
  await Promise.all(sourcePaths.map(async (p) => [p, await hash(p)])),
);
const nativeInputHashes: Record<string, string> = {};
async function native(path: string) {
  nativeInputHashes[path] = await hash(path);
  return Bun.file(path).json();
}
type Comparison = {
  exact: boolean;
  different: number;
  values: number;
  first: null | { index: number; actual: number; expected: number };
};
function compare(a: ArrayLike<number>, b: ArrayLike<number>): Comparison {
  if (a.length !== b.length) throw new Error(`Shape mismatch: ${a.length}/${b.length}`);
  let different = 0;
  let first: Comparison["first"] = null;
  for (let i = 0; i < a.length; i++) {
    if (!Object.is(a[i], b[i])) {
      different++;
      first ??= { index: i, actual: a[i], expected: b[i] };
    }
  }
  return { exact: different === 0, different, values: a.length, first };
}
const flat = (rows: number[][]) => rows.flat();
function historicalLu(input: number[][]) {
  const factor = new LuDecomposition(new Matrix(input));
  const lower = factor.lowerTriangularMatrix.to2DArray();
  const permutation = factor.pivotPermutationVector;
  const result = lower.map((row) => row.slice());
  for (let row = 0; row < lower.length; row++) result[permutation[row]] = lower[row];
  return result;
}
const sameInputLu: any[] = [];
const sameInputQr: any[] = [];
const packedQr: any[] = [];
for (const filename of new Bun.Glob("*.json").scanSync(
  ".cache/lightkurve-parity/pca-closure-internal",
)) {
  const path = `.cache/lightkurve-parity/pca-closure-internal/${filename}`;
  const trace = await native(path);
  if (!trace.stages || !trace.matrices) continue;
  for (const stage of trace.stages) {
    let index = 0;
    for (const operation of stage.operations) {
      if (operation.kind !== "lu" && operation.kind !== "qr") continue;
      const input = trace.matrices[operation.input.sha256].values;
      const expected = trace.matrices[operation.result[0].sha256].values;
      const record = {
        case: filename.replace(/\.json$/, ""),
        stage: stage.name,
        index: index++,
        shape: [input.length, input[0].length],
        inputHash: operation.input.sha256,
        expectedHash: operation.result[0].sha256,
      };
      if (operation.kind === "lu") {
        sameInputLu.push({
          ...record,
          actual: compare(flat(permutedLower(new Matrix(input)).to2DArray()), flat(expected)),
          historical: compare(flat(historicalLu(input)), flat(expected)),
        });
      } else {
        sameInputQr.push({
          ...record,
          actual: compare(flat(pcaOrthogonalMatrix(new Matrix(input)).to2DArray()), flat(expected)),
          historical: compare(
            flat(new QrDecomposition(new Matrix(input)).orthogonalMatrix.to2DArray()),
            flat(expected),
          ),
        });
      }
    }
  }
}
const independent = await native(".cache/lightkurve-parity/pca-factor-native.json");
const independentLu = independent.cases.map((fixture: any) => ({
  id: fixture.id,
  shape: [fixture.input.length, fixture.input[0].length],
  actual: compare(flat(permutedLower(new Matrix(fixture.input)).to2DArray()), flat(fixture.lu)),
  historical: compare(flat(historicalLu(fixture.input)), flat(fixture.lu)),
}));
for (const path of [
  ".cache/lightkurve-parity/pca-qr-kernel-native.json",
  ".cache/lightkurve-parity/pca-qr-independent-native.json",
]) {
  for (const fixture of await native(path)) {
    const factor = pcaQrFactorization(new Matrix(fixture.input));
    if (!factor) throw new Error(`Unexpected QR fallback: ${fixture.id}`);
    packedQr.push({
      id: fixture.id,
      family: path.includes("independent") ? "independent" : "actual",
      shape: [fixture.input.length, fixture.input[0].length],
      packed: compare(flat(factor.packed), flat(fixture.packed)),
      tau: compare(factor.tau, fixture.tau),
      orthogonal: compare(flat(factor.orthogonal.to2DArray()), flat(fixture.q)),
    });
  }
}
const reflectorControls: any[] = [];
const steps = await native(".cache/lightkurve-parity/pca-qr-steps-native.json");
for (const trace of steps) {
  for (const step of trace.steps)
    reflectorControls.push({
      id: `${trace.id}:${step.k}`,
      length: step.column.length - 1,
      norm: compare([reflectorNorm(Float64Array.from(step.column.slice(1)))], [step.norm]),
    });
}
const norms = await native(".cache/lightkurve-parity/pca-norm-native-independent.json");
const independentNorms = norms.map((fixture: any) => ({
  id: fixture.id,
  length: fixture.values.length,
  domain: fixture.values.length >= 64 ? "native-exact-long" : "excluded-small-fallback",
  comparison: compare([reflectorNorm(Float64Array.from(fixture.values))], [fixture.expected]),
}));
const caseBranches: any[] = [];
for (const filename of new Bun.Glob("*.json").scanSync(
  ".cache/lightkurve-parity/pld-prestage-audit",
)) {
  const path = `.cache/lightkurve-parity/pld-prestage-audit/${filename}`;
  const fixture = await Bun.file(path).json();
  if (!fixture.stages) continue;
  const stages = fixture.stages.map((stage: any) => {
    const columns = stage.center.length;
    const rows = stage.input.length / columns;
    const k = stage.vectors.length;
    const block = k + 2;
    const branch =
      block >= rows / 1.25 || block >= columns / 1.25
        ? "full-svd"
        : rows >= columns
          ? "randomized-tall"
          : "randomized-wide";
    return {
      name: stage.name,
      shape: [rows, columns],
      k,
      block,
      branch,
      storage: stage.storage,
      inputHash: stage.input.sha256,
      centerHash: stage.center.sha256,
    };
  });
  caseBranches.push({
    id: fixture.id,
    fixtureSha256: await hash(path),
    firstBranch: stages[0]?.branch,
    stages,
  });
}
caseBranches.sort((a, b) => a.id.localeCompare(b.id));
if (caseBranches.length !== 470)
  throw new Error(`Expected all 470 native-success PLD cases; got ${caseBranches.length}`);
const firstBranches: Record<string, number> = {};
const allBranches: Record<string, number> = {};
for (const row of caseBranches) {
  firstBranches[row.firstBranch] = (firstBranches[row.firstBranch] ?? 0) + 1;
  for (const stage of row.stages) allBranches[stage.branch] = (allBranches[stage.branch] ?? 0) + 1;
}
const summary = {
  actualLuArrays: sameInputLu.length,
  exactActualLuArrays: sameInputLu.filter((row) => row.actual.exact).length,
  actualQrArrays: sameInputQr.length,
  exactActualQrArrays: sameInputQr.filter((row) => row.actual.exact).length,
  independentLuArrays: independentLu.length,
  exactIndependentLuArrays: independentLu.filter((row: any) => row.actual.exact).length,
  packedQrArrays: packedQr.length,
  exactPackedQrArrays: packedQr.filter(
    (row) => row.packed.exact && row.tau.exact && row.orthogonal.exact,
  ).length,
  actualReflectorNorms: reflectorControls.length,
  exactActualReflectorNorms: reflectorControls.filter((row) => row.norm.exact).length,
  independentNorms: independentNorms.length,
  exactIndependentNorms: independentNorms.filter((row: any) => row.comparison.exact).length,
  independentLongNorms: independentNorms.filter((row: any) => row.domain === "native-exact-long")
    .length,
  exactIndependentLongNorms: independentNorms.filter(
    (row: any) => row.domain === "native-exact-long" && row.comparison.exact,
  ).length,
  excludedSmallNormDifferences: independentNorms.filter(
    (row: any) => row.domain === "excluded-small-fallback" && !row.comparison.exact,
  ).length,
  firstBranches,
  allBranches,
};
for (const path of sourcePaths)
  if ((await hash(path)) !== applicationSourceHashes[path])
    throw new Error(`Source changed during validation: ${path}`);
const plan = await Bun.file(".cache/lightkurve-parity/workflows/plan.json").json();
await Bun.write(
  "docs/lightkurve-pca-factor-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      matrixSha256: plan.matrixSha256,
      comparison: "Object.is for every binary64 result; no tolerance or sign alignment",
      applicationSourceHashes,
      nativeInputHashes,
      instrumentation:
        "Direct production exports pcaQrFactorization and pcaReflectorNorm; source hashes checked before/after.",
      summary,
      sameInputLu,
      sameInputQr,
      independentLu,
      packedQr,
      reflectorControls,
      independentNorms,
      caseBranches,
      limitation:
        "QR native exact domain requires rows-columns>=64 and nonzero intermediate values between 2^-400 and 2^400; other shapes/ranges use established ml-matrix QR fallback without native-bit equivalence claim. Branch classification covers all 470 inputs; same-input kernel controls cover the captured representative inputs only. Full-case replay receipts establish subsequent first-boundary location separately.",
    },
    null,
    2,
  ) + "\n",
);
console.log(JSON.stringify(summary));
if (
  summary.actualLuArrays !== summary.exactActualLuArrays ||
  summary.actualQrArrays !== summary.exactActualQrArrays ||
  summary.independentLuArrays !== summary.exactIndependentLuArrays ||
  summary.packedQrArrays !== summary.exactPackedQrArrays ||
  summary.actualReflectorNorms !== summary.exactActualReflectorNorms ||
  summary.independentLongNorms !== summary.exactIndependentLongNorms
)
  process.exitCode = 1;
