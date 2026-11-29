/** Validate the production C GEMV schedule against cached independent native products
 * and captured real corrector model inputs. No tolerance, rounding, or fitted constants.
 */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { multiplyDenseRowMajor } from "../../apps/web/src/lib/numerics/blas/blas-dense-row-major";

const { values } = parseArgs({
  options: {
    "native-reference": {
      type: "string",
      default: ".cache/lightkurve-parity/dense-gemv-closure/native.json",
    },
    output: { type: "string", default: "docs/lightkurve-dense-gemv-closure.json" },
  },
});
const sourcePaths = [
  "apps/web/src/lib/numerics/blas/blas-dense-row-major.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
  "scripts/lightkurve-parity/dense-gemv-closure.py",
  "scripts/lightkurve-parity/dense-gemv-closure.ts",
];
const sha256 = async (file: string) =>
  createHash("sha256")
    .update(await readFile(file))
    .digest("hex");
const sourceHashes = Object.fromEntries(
  await Promise.all(sourcePaths.map(async (path) => [path, await sha256(path)])),
);
type NativeProduct = {
  id: string;
  shape?: [number, number];
  columns: number[][];
  coefficients: number[];
  expected: number[];
  layout?: string;
  group?: string;
};
const verifiedCases: {
  id: string;
  family: string;
  shape: [number, number];
  exactValues: number;
  expectedValues: number;
}[] = [];
const failures: {
  id: string;
  family: string;
  rows: number;
  width: number;
  different: number;
  first: number[];
}[] = [];
const totals: Record<
  string,
  {
    arrays: number;
    values: number;
    exactArrays: number;
    exactValues: number;
    historicalSequentialDifferentValues: number;
  }
> = {};
function verify(family: string, fixture: NativeProduct) {
  const columns = fixture.columns.map((column) => Float64Array.from(column));
  const weights = Float64Array.from(fixture.coefficients);
  const rows = fixture.expected.length;
  const actual = multiplyDenseRowMajor(columns, weights, rows);
  const mismatch = fixture.expected.flatMap((expected, row) =>
    Object.is(actual[row], expected) ? [] : [row],
  );
  let historical = 0;
  for (let row = 0; row < rows; row++) {
    let sum = 0;
    for (let k = 0; k < weights.length; k++) sum += columns[k][row] * weights[k];
    historical += Number(!Object.is(sum, fixture.expected[row]));
  }
  const total = (totals[family] ??= {
    arrays: 0,
    values: 0,
    exactArrays: 0,
    exactValues: 0,
    historicalSequentialDifferentValues: 0,
  });
  total.arrays++;
  total.values += rows;
  total.exactArrays += Number(mismatch.length === 0);
  total.exactValues += rows - mismatch.length;
  total.historicalSequentialDifferentValues += historical;
  verifiedCases.push({
    id: fixture.id,
    family,
    shape: [rows, weights.length],
    exactValues: rows - mismatch.length,
    expectedValues: rows,
  });
  if (mismatch.length)
    failures.push({
      id: fixture.id,
      family,
      rows,
      width: weights.length,
      different: mismatch.length,
      first: mismatch.slice(0, 8),
    });
}
const native = await Bun.file(values["native-reference"]!).json();
for (const fixture of native.cases) verify(`independent-${fixture.group}`, fixture);
for (const file of await Bun.file(
  ".cache/lightkurve-parity/pca-closure/dot-manifest.json",
).json()) {
  const fixture: NativeProduct = await Bun.file(file).json();
  if (fixture.layout === "C") verify("actual-pld-C-full-model", fixture);
}
for (const file of new Bun.Glob("*.json").scanSync(
  ".cache/lightkurve-parity/regression-closure-models",
)) {
  if (file.endsWith(".output.json")) continue;
  const fixture = await Bun.file(
    `.cache/lightkurve-parity/regression-closure-models/${file}`,
  ).json();
  if (fixture.expected) verify("actual-sff-C-full-model", fixture);
}
for (const file of new Bun.Glob("random-C-*.json").scanSync(
  ".cache/lightkurve-parity/pca-closure-dot-random",
)) {
  const fixture: NativeProduct = await Bun.file(
    `.cache/lightkurve-parity/pca-closure-dot-random/${file}`,
  ).json();
  // A one-row matrix takes native DDOT's separate dispatch, outside the corrector model shapes.
  if (fixture.expected.length > 1) verify("independent-existing-C-matrices", fixture);
}
for (const path of sourcePaths) {
  if ((await sha256(path)) !== sourceHashes[path])
    throw new Error(`Source changed during validation: ${path}`);
}
await Bun.write(
  values.output!,
  JSON.stringify(
    {
      schemaVersion: 1,
      comparison: "Object.is for every binary64 result; no tolerance or decimal rounding",
      nativeMetadata: native.metadata,
      productionSourceHashes: sourceHashes,
      arithmetic: {
        largeMatrix:
          "For rows>=8 and rows*columns>=1024: 32 cyclic fused multiply-add accumulators; cross-halving 32->16->8->4; left-associated sum of the final four lanes.",
        smallMatrix:
          "Independent 256-column blocks; lengths below4 use sequential separately-rounded products. Otherwise two FMA lanes until the final1/2 terms; separately-rounded tail products; low+high. Block results are added sequentially.",
        scope:
          "Every captured real C model and every independent C matrix with at least two rows is verified. One-row DDOT dispatch is a separate native routine and is not used by the captured corrector model workflows.",
        origin:
          "Original arithmetic reconstruction from independent native inputs, shape/layout changes, and exact-result controls. No target values, coefficient corrections, or target-specific branches.",
      },
      totals,
      verifiedCases,
      failures,
    },
    null,
    2,
  ) + "\n",
);
console.log(JSON.stringify({ totals, failures: failures.length }));
if (failures.length) process.exitCode = 1;
