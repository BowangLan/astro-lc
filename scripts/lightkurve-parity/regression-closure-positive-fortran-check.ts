/** Positive Fortran DGEMM actual and independent arithmetic proof. */
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import { multiplyFortranMatrices } from "../../apps/web/src/lib/numerics/blas/blas-fortran-matrix-product";
import { compareExact } from "./exact-comparison";

type Matrix = number[][];
type Layout = { left: string; right: string; output: string; sha256: string };
type NativeFixture = {
  id: string;
  shape: [number, number, number];
  currentDomain: boolean;
  left: Matrix;
  right: Matrix;
  expected: Record<string, Matrix>;
  layouts: Layout[];
};
const digest = async (path: string) =>
  createHash("sha256")
    .update(new Uint8Array(await Bun.file(path).arrayBuffer()))
    .digest("hex");
const sources = [
  "apps/web/src/lib/numerics/blas/blas-fortran-matrix-product.ts",
  "apps/web/src/lib/numerics/blas/blas-dense-column-major.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const sourceHashes = Object.fromEntries(
  await Promise.all(sources.map(async (path) => [path, await digest(path)])),
);
const actualPath = ".cache/lightkurve-parity/pca-general-svd/composition-gemm-inputs.json";
const manifestPath = ".cache/lightkurve-parity/positive-fortran-gemm/manifest.json";
const generatorPath = "scripts/lightkurve-parity/regression-closure-positive-fortran-reference.py";
const actualSha256 = await digest(actualPath);
const manifestSha256 = await digest(manifestPath);
const manifest = await Bun.file(manifestPath).json();
if (
  manifest.generatorSha256 !== (await digest(generatorPath)) ||
  manifest.actualOperandsSha256 !== actualSha256
)
  throw new Error("Stale positive Fortran native manifest");
const actual: {
  cases: { id: string; route: string; left: Matrix; right: Matrix; expected: Matrix }[];
} = await Bun.file(actualPath).json();
if (new Set(actual.cases.map((item) => item.id)).size !== actual.cases.length)
  throw new Error("Duplicate captured Fortran product identity");
const actualResults = actual.cases.map((item) => ({
  id: item.id,
  route: item.route,
  shape: [item.left.length, item.right.length, item.right[0].length],
  comparison: compareExact(
    multiplyFortranMatrices(item.left, item.right).flatMap((row) => Array.from(row)),
    item.expected.flat(),
  ),
}));
const results = [];
for (const entry of manifest.cases) {
  if ((await digest(entry.path)) !== entry.sha256)
    throw new Error(`Stale native Fortran fixture ${entry.id}`);
  const item: NativeFixture = JSON.parse(
    gunzipSync(Buffer.from(await Bun.file(entry.path).arrayBuffer())).toString(),
  );
  if (item.id !== entry.id || item.layouts.length !== 4)
    throw new Error("Invalid native Fortran fixture identity/layouts");
  const output = multiplyFortranMatrices(item.left, item.right).flatMap((row) => Array.from(row));
  const comparisons = item.layouts.map((layout) => {
    const expected = item.expected[layout.sha256];
    if (!expected) throw new Error("Missing native Fortran layout output");
    const bytes = Float64Array.from(expected.flat());
    if (createHash("sha256").update(bytes).digest("hex") !== layout.sha256)
      throw new Error("Stale native Fortran output bits");
    return { ...layout, comparison: compareExact(output, expected.flat()) };
  });
  results.push({
    id: item.id,
    shape: item.shape,
    currentDomain: item.currentDomain,
    nativeArtifactSha256: entry.sha256,
    comparisons,
  });
}
for (const path of sources)
  if ((await digest(path)) !== sourceHashes[path])
    throw new Error("Fortran product source changed during proof");
if ((await digest(actualPath)) !== actualSha256 || (await digest(manifestPath)) !== manifestSha256)
  throw new Error("Fortran native operands changed during proof");
const counts = {
  actualProducts: actualResults.length,
  exactActualProducts: actualResults.filter((item) => item.comparison.exact).length,
  independentFixtures: results.length,
  exactIndependentFixtures: results.filter((item) =>
    item.comparisons.every((layout) => layout.comparison.exact),
  ).length,
  nativeLayoutControls: results.reduce((sum, item) => sum + item.comparisons.length, 0),
  exactNativeLayoutControls: results.reduce(
    (sum, item) => sum + item.comparisons.filter((layout) => layout.comparison.exact).length,
    0,
  ),
  currentShapeFixtures: results.filter((item) => item.currentDomain).length,
};
const output = {
  schemaVersion: 1,
  sourceHashes,
  validatorSha256: await digest(import.meta.path),
  generatorSha256: await digest(generatorPath),
  nativeManifestSha256: manifestSha256,
  actualOperandsSha256: actualSha256,
  nativeRuntime: manifest.nativeRuntime,
  domain: {
    currentShapes: manifest.currentShapes,
    contract:
      "logical row arrays; positive alpha=1,beta=0; Fortran-output DGEMM; exact claims bind to captured SVD products and independently tested shapes",
  },
  counts,
  actualResults,
  results,
};
await Bun.write(
  "docs/lightkurve-positive-fortran-gemm-closure.json",
  JSON.stringify(output, null, 2) + "\n",
);
console.log("PositiveFortran", counts);
if (
  counts.actualProducts !== counts.exactActualProducts ||
  counts.independentFixtures !== counts.exactIndependentFixtures
)
  process.exitCode = 1;
