/** Full production-factor/native-forward controls for all SFF case phases. */
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import { solveLowerVector } from "./regression-closure-lower-vector-kernel";
import { compareExact } from "./exact-comparison";
const digest = async (p: string) =>
  createHash("sha256")
    .update(new Uint8Array(await Bun.file(p).arrayBuffer()))
    .digest("hex");
const manifestPath = ".cache/lightkurve-parity/lu-all-actual/manifest.json",
  referencePath = ".cache/lightkurve-parity/lu-all-actual/lower-native.json";
const manifest = await Bun.file(manifestPath).json(),
  reference = await Bun.file(referencePath).json();
if ((await digest(manifestPath)) !== reference.nativeManifestSha256)
  throw new Error("Stale native forward references");
const byTuple = new Map(reference.results.map((r: any) => [r.tupleSha256, r]));
const sourcePaths = [
  "scripts/lightkurve-parity/regression-closure-lower-vector-kernel.ts",
  "scripts/lightkurve-parity/centroid-closure-packed-dot.ts",
  "apps/web/src/lib/numerics/lapack/lapack-panel-trsm.ts",
  "apps/web/src/lib/numerics/blas/blas-schur-complement.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const sourceHashes = Object.fromEntries(
  await Promise.all(sourcePaths.map(async (p) => [p, await digest(p)])),
);
const results = [];
for (const s of manifest.systems) {
  const x = JSON.parse(gunzipSync(Buffer.from(await Bun.file(s.path).arrayBuffer())).toString());
  const e: any = byTuple.get(s.tupleSha256);
  const actual = solveLowerVector(x.nativeDgesvLu, e.permuted),
    comparison = compareExact(actual, e.lowerExpected);
  results.push({ tupleSha256: s.tupleSha256, n: s.n, users: s.users, comparison });
  if (!comparison.exact)
    console.log("LowerMismatch", s.n, s.tupleSha256, s.users, comparison.firstMismatch);
}
for (const p of sourcePaths)
  if ((await digest(p)) !== sourceHashes[p]) throw new Error("Forward-kernel source changed");
const byResult = new Map(results.map((r) => [r.tupleSha256, r]));
const bindings = manifest.bindings.map((b: any) => ({
  ...b,
  lower: byResult.get(b.tupleSha256)?.comparison,
}));
await Bun.write(
  "docs/lightkurve-all-sff-lower-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      sourceHashes,
      validatorSha256: await digest(import.meta.path),
      nativeManifestSha256: await digest(manifestPath),
      nativeForwardSha256: await digest(referencePath),
      counts: {
        uniqueTuples: results.length,
        exactTuples: results.filter((r) => r.comparison.exact).length,
        bindings: bindings.length,
        exactBindings: bindings.filter((r: any) => r.lower.exact).length,
      },
      results,
      bindings,
    },
    null,
    2,
  ) + "\n",
);
console.log("AllLower", results.length, results.filter((r) => r.comparison.exact).length);
