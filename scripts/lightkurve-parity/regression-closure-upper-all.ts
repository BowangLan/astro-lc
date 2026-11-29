/** All cached native first/final SFF systems challenge the portable upper solve. */
import { gunzipSync } from "node:zlib";
import { solveUpperVector } from "../../apps/web/src/lib/numerics/lapack/lapack-triangular-solves";
import { solveDenseLinearSystem } from "../../apps/web/src/lib/numerics/lapack/lapack-linear-solve";
import { compareExact } from "./exact-comparison";
const manifestPath = ".cache/lightkurve-parity/lu-all-actual/manifest.json";
const forwardPath = ".cache/lightkurve-parity/lu-all-actual/lower-native.json";
const fixturePath = "apps/web/tests/fixtures/lapack-solve-reference.json";
const digest = async (path: string) =>
  Bun.CryptoHasher.hash("sha256", await Bun.file(path).arrayBuffer(), "hex");
const sourcePaths = [
  "apps/web/src/lib/numerics/lapack/lapack-linear-solve.ts",
  "apps/web/src/lib/numerics/lapack/lapack-lu-factorization.ts",
  "apps/web/src/lib/numerics/lapack/lapack-lu-types.ts",
  "apps/web/src/lib/numerics/lapack/lapack-panel-trsm.ts",
  "apps/web/src/lib/numerics/lapack/lapack-triangular-solves.ts",
  "apps/web/src/lib/numerics/blas/blas-schur-complement.ts",
  "apps/web/src/lib/numerics/blas/blas-packed-dot.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const sourceHashes = Object.fromEntries(
  await Promise.all(sourcePaths.map(async (path) => [path, await digest(path)])),
);
const manifest = await Bun.file(manifestPath).json();
const forward = await Bun.file(forwardPath).json();
const byId = new Map(forward.results.map((r: any) => [r.tupleSha256, r]));
const results = [];
const complete = process.argv.includes("--complete");
for (const [index, item] of manifest.systems.entries()) {
  const compressed = await Bun.file(item.path).arrayBuffer();
  if (Bun.CryptoHasher.hash("sha256", compressed, "hex") !== item.sha256)
    throw new Error(`Native tuple changed ${item.tupleSha256}`);
  const native = JSON.parse(gunzipSync(Buffer.from(compressed)).toString());
  const f: any = byId.get(item.tupleSha256);
  if (!f.nativeCompositionExact || f.systemSha256 !== item.sha256)
    throw new Error("Native forward binding differs");
  const upper = solveUpperVector(native.nativeDgesvLu, f.lowerExpected);
  let full: any = null;
  if (complete) {
    const coefficient = solveDenseLinearSystem(native.normal, native.target);
    full = compareExact(coefficient, native.nativeCoefficients);
  }
  results.push({
    tupleSha256: item.tupleSha256,
    n: item.n,
    nativeArtifactSha256: item.sha256,
    fitBindings: item.users.length,
    upper: compareExact(upper, native.nativeCoefficients),
    full,
  });
  if (index % 100 === 99) console.log("Portable upper", index + 1);
}
const independent = [];
if (complete) {
  const fixtures = await Bun.file(fixturePath).json();
  for (const fixture of fixtures.cases) {
    let state = fixture.seed >>> 0;
    const next = () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296 - 0.5;
    };
    const matrix = Array.from({ length: fixture.n }, (_, row) =>
      Float64Array.from(
        { length: fixture.n },
        (_, col) => next() + (fixture.family === "diagonal" && row === col ? fixture.n : 0),
      ),
    );
    const target = Float64Array.from({ length: fixture.n }, next);
    const bytes = Float64Array.from([...matrix.flatMap((row) => [...row]), ...target]);
    const inputSha256 = Bun.CryptoHasher.hash("sha256", new Uint8Array(bytes.buffer), "hex");
    if (inputSha256 !== fixture.inputSha256) throw new Error("Independent input identity differs");
    independent.push({
      n: fixture.n,
      family: fixture.family,
      seed: fixture.seed,
      inputSha256,
      coefficients: compareExact(solveDenseLinearSystem(matrix, target), fixture.expected),
    });
  }
}
for (const path of sourcePaths)
  if ((await digest(path)) !== sourceHashes[path]) throw new Error(`Source changed: ${path}`);
const report = {
  schemaVersion: 1,
  matrixSha256: manifest.matrixSha256,
  validatorSha256: await digest(import.meta.path),
  sourceHashes,
  nativeManifest: { path: manifestPath, sha256: await digest(manifestPath) },
  nativeForwardVectors: { path: forwardPath, sha256: await digest(forwardPath) },
  independentReference: { path: fixturePath, sha256: await digest(fixturePath) },
  nativeEnvironment: manifest.metadata.nativeEnvironment,
  comparison: "Exact numeric arrays; matching NaNs and signed zeros equal; no tolerance.",
  productionInputs:
    "Full solve receives only normal and target, without native factors or substituted coefficients. The separate upper-only probe receives native factors and forward vectors.",
  uniqueSystems: results.length,
  caseFitBindings: manifest.caseFitBindings,
  counts: {
    upperExact: results.filter((r) => r.upper.exact).length,
    fullExact: complete ? results.filter((r) => r.full.exact).length : null,
    exactFitBindings: complete
      ? results.reduce((sum, r) => sum + (r.full.exact ? r.fitBindings : 0), 0)
      : null,
    independentSystems: independent.length,
    independentExact: independent.filter((r) => r.coefficients.exact).length,
  },
  results,
  independent,
};
await Bun.write(
  ".cache/lightkurve-parity/regression-upper-all-results.json",
  JSON.stringify(report, null, 2) + "\n",
);
if (complete)
  await Bun.write(
    "docs/lightkurve-linear-solve-closure.json",
    JSON.stringify(report, null, 2) + "\n",
  );
console.log(
  JSON.stringify(
    {
      counts: report.counts,
      failed: results.filter((r) => !r.upper.exact || (complete && !r.full.exact)).slice(0, 12),
    },
    null,
    2,
  ),
);
process.exitCode =
  results.some((r) => !r.upper.exact || (complete && !r.full.exact)) ||
  independent.some((r) => !r.coefficients.exact)
    ? 1
    : 0;
