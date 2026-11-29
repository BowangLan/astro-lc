/** Strict independent DGEMM fixtures; source-bound durable kernel proof. */
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import { multiplyDenseMatrices } from "../../apps/web/src/lib/numerics/blas/blas-dense-matrix-product";
import { compareExact } from "./exact-comparison";
const digest = async (path: string) =>
  createHash("sha256")
    .update(new Uint8Array(await Bun.file(path).arrayBuffer()))
    .digest("hex");
const sources = [
  "apps/web/src/lib/numerics/blas/blas-dense-matrix-product.ts",
  "apps/web/src/lib/numerics/blas/blas-dense-row-major.ts",
  "apps/web/src/lib/numerics/blas/blas-dense-column-major.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const sourceHashes = Object.fromEntries(
  await Promise.all(sources.map(async (path) => [path, await digest(path)])),
);
const directory = process.argv[2] ?? ".cache/lightkurve-parity/regression-closure-pca-gemm-random";
const manifestPath = `${directory}/manifest.json`;
const manifest = await Bun.file(manifestPath).json();
const results = [];
for (const item of manifest) {
  if ((await digest(item.path)) !== item.sha256) throw new Error("Stale native matrix");
  const x = JSON.parse(gunzipSync(Buffer.from(await Bun.file(item.path).arrayBuffer())).toString());
  const actual = multiplyDenseMatrices(x.left, x.right).flatMap((row) => Array.from(row));
  results.push({
    id: x.id,
    shape: x.shape,
    layout: x.layout,
    workflowShape: x.workflowShape,
    nativeFixtureSha256: item.sha256,
    comparison: compareExact(actual, x.expected.flat()),
  });
  if (results.length % 100 === 0)
    console.log(
      "Independent GEMM",
      results.length,
      results.filter((r) => !r.comparison.exact).length,
    );
}
for (const path of sources)
  if ((await digest(path)) !== sourceHashes[path]) throw new Error("Kernel sources changed");
const internalPath = ".cache/lightkurve-parity/regression-closure-pca-gemm/internal-summary.json";
const internal = await Bun.file(internalPath).json();
const initialPath = ".cache/lightkurve-parity/regression-closure-pca-gemm/summary.json";
const initial = await Bun.file(initialPath).json();
const nativeInternalTraceHashes = Object.fromEntries(
  await Promise.all(
    [...new Set(internal.results.map((row: any) => row.file))].map(async (file: any) => [
      file,
      await digest(`.cache/lightkurve-parity/pca-closure-internal/${file}`),
    ]),
  ),
);
await Bun.write(
  process.argv[3] ?? "docs/lightkurve-pca-gemm-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      kernelSourceHashes: sourceHashes,
      validatorSha256: await digest(import.meta.path),
      nativeGeneratorSha256: await digest(
        directory.endsWith("-domain")
          ? "scripts/lightkurve-parity/regression-closure-pca-gemm-domain.py"
          : "scripts/lightkurve-parity/regression-closure-pca-gemm-random.py",
      ),
      nativeInternalTraceHashes,
      internalValidatorSha256: await digest(
        "scripts/lightkurve-parity/regression-closure-pca-gemm-internal.ts",
      ),
      initialProjectionValidatorSha256: await digest(
        "scripts/lightkurve-parity/regression-closure-pca-gemm.ts",
      ),
      nativeInitialProjectionManifestSha256: await digest(
        ".cache/lightkurve-parity/regression-closure-pca-gemm/manifest.json",
      ),
      nativeManifestSha256: await digest(manifestPath),
      comparison: "Exact numerical equality, signed zeros equal, no tolerance.",
      counts: {
        independent: results.length,
        independentExact: results.filter((r) => r.comparison.exact).length,
        workflowFixtures: results.filter((r) => r.workflowShape).length,
        workflowExact: results.filter((r) => r.workflowShape && r.comparison.exact).length,
        additionalRankFixtures: results.filter((r) => r.workflowShape === false).length,
        additionalRankExact: results.filter((r) => r.workflowShape === false && r.comparison.exact)
          .length,
        internal: internal.results.length,
        internalExact: internal.results.filter((r: any) => r.comparison.exact).length,
        initialBasis: initial.results.length,
        initialBasisExact: initial.results.filter(
          (r: any) => r.initialBasisSequentialFmaWithNativeLayoutCentering.exact,
        ).length,
      },
      independent: results,
      internal: internal.results,
      initialBasis: initial.results,
    },
    null,
    2,
  ) + "\n",
);
console.log(
  "Independent GEMM complete",
  results.length,
  results.filter((r) => !r.comparison.exact).length,
);
