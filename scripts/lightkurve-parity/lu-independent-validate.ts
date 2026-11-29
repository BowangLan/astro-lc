/** Challenge the actual production factorizer on independent native matrices. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { factorLu } from "../../apps/web/src/lib/numerics/lapack/lapack-lu-factorization";
const paths = [
  "apps/web/src/lib/numerics/lapack/lapack-lu-factorization.ts",
  "apps/web/src/lib/numerics/lapack/lapack-panel-trsm.ts",
  "apps/web/src/lib/numerics/lapack/lapack-lu-types.ts",
  "apps/web/src/lib/numerics/blas/blas-schur-complement.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
  "scripts/lightkurve-parity/lu-independent-reference.py",
  "scripts/lightkurve-parity/lu-independent-validate.ts",
];
const sha = async (p: string) =>
  createHash("sha256")
    .update(await readFile(p))
    .digest("hex");
const sourceHashes = Object.fromEntries(
  await Promise.all(paths.map(async (p) => [p, await sha(p)])),
);
const manifestPath = ".cache/lightkurve-parity/lu-independent/manifest.json";
const manifest = await Bun.file(manifestPath).json();
const results = [];
for (const entry of manifest.cases) {
  if ((await sha(entry.path)) !== entry.sha256)
    throw new Error(`Native input changed: ${entry.id}`);
  const fixture = JSON.parse(
    new TextDecoder().decode(
      Bun.gunzipSync(new Uint8Array(await Bun.file(entry.path).arrayBuffer())),
    ),
  );
  const result = factorLu(fixture.normal);
  let luDifferent = 0,
    pivotDifferent = 0;
  let first = null;
  for (let i = 0; i < result.lu.length; i++) {
    pivotDifferent += Number(result.pivots[i] !== fixture.nativeDgesvPivots[i]);
    for (let j = 0; j < result.lu.length; j++) {
      if (result.lu[i][j] !== fixture.nativeDgesvLu[i][j]) {
        luDifferent++;
        first ??= {
          row: i,
          column: j,
          actual: result.lu[i][j],
          expected: fixture.nativeDgesvLu[i][j],
        };
      }
    }
  }
  results.push({ ...entry, info: result.info, luDifferent, pivotDifferent, first });
}
for (const path of paths)
  if ((await sha(path)) !== sourceHashes[path])
    throw new Error(`Source changed during validation: ${path}`);
const failures = results.filter(
  (row) => row.info !== 0 || row.luDifferent !== 0 || row.pivotDifferent !== 0,
);
await Bun.write(
  "docs/lightkurve-lu-independent-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      comparison: "Exact numerical array equality; signed zeros numerically equal; no tolerance",
      sourceHashes,
      nativeManifestSha256: await sha(manifestPath),
      nativeMetadata: manifest.metadata,
      cases: results.length,
      exactCases: results.length - failures.length,
      results,
    },
    null,
    2,
  ) + "\n",
);
console.log(
  JSON.stringify({ cases: results.length, exact: results.length - failures.length, failures }),
);
if (failures.length) process.exitCode = 1;
