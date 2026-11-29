/** Every SFF native-success first/final factorization; no tolerance or substitution. */
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import { factorLu as factorHybrid } from "../../apps/web/src/lib/numerics/lapack/lapack-lu-factorization";
import { compareExact } from "./exact-comparison";
const digest = async (path: string) =>
  createHash("sha256")
    .update(new Uint8Array(await Bun.file(path).arrayBuffer()))
    .digest("hex");
const sources = [
  "apps/web/src/lib/numerics/lapack/lapack-lu-factorization.ts",
  "apps/web/src/lib/numerics/lapack/lapack-lu-types.ts",
  "apps/web/src/lib/numerics/lapack/lapack-panel-trsm.ts",
  "apps/web/src/lib/numerics/blas/blas-schur-complement.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const sourceHashes = Object.fromEntries(
  await Promise.all(sources.map(async (p) => [p, await digest(p)])),
);
const manifestPath = ".cache/lightkurve-parity/lu-all-actual/manifest.json";
const manifest = await Bun.file(manifestPath).json();
const results = [];
for (const system of manifest.systems) {
  if ((await digest(system.path)) !== system.sha256)
    throw new Error("Stale all-case native matrix");
  const x = JSON.parse(
    gunzipSync(Buffer.from(await Bun.file(system.path).arrayBuffer())).toString(),
  );
  const { lu, pivots } = factorHybrid(x.normal);
  const comparison = compareExact(
    lu.flatMap((row) => Array.from(row)),
    x.nativeDgesvLu.flat(),
  );
  const pivotComparison = compareExact(pivots, x.nativeDgesvPivots);
  results.push({
    tupleSha256: system.tupleSha256,
    n: system.n,
    path: system.path,
    nativeArtifactSha256: system.sha256,
    users: system.users,
    lu: comparison,
    pivots: pivotComparison,
  });
  if (!comparison.exact || !pivotComparison.exact)
    console.log(
      "FactorMismatch",
      system.n,
      system.tupleSha256,
      system.users,
      comparison.firstMismatch,
    );
  if (results.length % 25 === 0)
    console.log(
      "FactorTuples",
      results.length,
      results.filter((r) => !r.lu.exact || !r.pivots.exact).length,
    );
}
for (const path of sources)
  if ((await digest(path)) !== sourceHashes[path])
    throw new Error("Factor source changed during validation");
const byTuple = new Map(results.map((r) => [r.tupleSha256, r]));
const bindings = manifest.bindings.map((binding: any) => ({
  ...binding,
  lu: byTuple.get(binding.tupleSha256)?.lu,
  pivots: byTuple.get(binding.tupleSha256)?.pivots,
}));
await Bun.write(
  "docs/lightkurve-all-sff-factor-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      sourceHashes,
      nativeManifestSha256: await digest(manifestPath),
      validatorSha256: await digest(import.meta.path),
      counts: {
        uniqueTuples: results.length,
        exactTuples: results.filter((r) => r.lu.exact && r.pivots.exact).length,
        bindings: bindings.length,
        exactBindings: bindings.filter((r: any) => r.lu.exact && r.pivots.exact).length,
      },
      results,
      bindings,
    },
    null,
    2,
  ) + "\n",
);
console.log(
  "Allfactorcounts",
  results.length,
  results.filter((r) => r.lu.exact && r.pivots.exact).length,
  bindings.length,
);
