/** Complete production DGESDD replay against cached and independent native arrays. */
import { createHash } from "node:crypto";
import { Matrix } from "../../apps/web/node_modules/ml-matrix";
import { pcaGeneralSingularValueDecomposition } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-general-svd";
import { pcaSingularValueDecomposition } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-svd";
import { lightkurveApplicationSourceHashes } from "./parity-application-sources";
const root = new URL("../../", import.meta.url).pathname;
const sha = (value: Uint8Array) => createHash("sha256").update(value).digest("hex");
const diff = (a: number[][] | number[], b: number[][] | number[]): number => {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  return a.reduce(
    (sum: number, value, i) =>
      sum +
      (Array.isArray(value)
        ? Array.isArray(b[i])
          ? diff(value, b[i] as number[])
          : value.length || 1
        : Number(value !== b[i])),
    0,
  );
};
const applicationSourceHashes = await lightkurveApplicationSourceHashes();
const inputs: { path: string; sha256: string }[] = [];
const results: {
  id: string;
  independent: boolean;
  portableDomain: boolean;
  fallbackReason: string | null;
  nativeTriangularMinimumMagnitude: number | null;
  shape: number[];
  comparisons: Record<string, { exact: boolean; different: number }>;
}[] = [];
const packagePath = "apps/web/node_modules/ml-matrix/package.json";
const entrypointPath = "apps/web/node_modules/ml-matrix/matrix.mjs";
const portableDependencies = {
  "ml-matrix": {
    version: (await Bun.file(`${root}${packagePath}`).json()).version,
    packagePath,
    packageSha256: sha(new Uint8Array(await Bun.file(`${root}${packagePath}`).arrayBuffer())),
    entrypointPath,
    entrypointSha256: sha(new Uint8Array(await Bun.file(`${root}${entrypointPath}`).arrayBuffer())),
  },
};
const manifest = await Bun.file(
  `${root}.cache/lightkurve-parity/pca-general-svd/manifest.json`,
).json();
async function check(path: string, independent: boolean) {
  const file = Bun.file(`${root}${path}`);
  inputs.push({ path, sha256: sha(new Uint8Array(await file.arrayBuffer())) });
  const json = await file.json();
  for (const c of independent ? json.cases : [json]) {
    const portableDomain = pcaGeneralSingularValueDecomposition(new Matrix(c.input)) !== null;
    if (portableDomain !== (c.expectedPortable ?? true))
      throw Error(`Portable domain marker differs: ${c.id}`);
    const result = pcaSingularValueDecomposition(new Matrix(c.input));
    const arrays = {
      u: result.leftSingularVectors.to2DArray(),
      s: result.diagonal,
      vt: result.rightSingularVectors.transpose().to2DArray(),
    };
    const comparisons = Object.fromEntries(
      [
        ["u", c.expectedU],
        ["s", c.expectedS],
        ["vt", c.expectedVt],
      ].map(([field, expected]) => {
        const different = diff(arrays[field as keyof typeof arrays], expected);
        return [field, { exact: different === 0, different }];
      }),
    );
    results.push({
      id: c.id ?? c.metadata.inputSha256,
      independent,
      portableDomain,
      fallbackReason: portableDomain ? null : "intermediate-triangular-exponent-domain",
      nativeTriangularMinimumMagnitude: c.nativeTriangularMinimumMagnitude ?? null,
      shape: [c.input.length, c.input[0].length],
      comparisons,
    });
  }
}
for (const row of manifest) await check(row.path, false);
await check(".cache/lightkurve-parity/pca-general-svd/independent.json", true);
if (
  JSON.stringify(applicationSourceHashes) !==
  JSON.stringify(await lightkurveApplicationSourceHashes())
)
  throw Error("Application sources changed during complete SVD replay");
const portable = results.filter((row) => row.portableDomain);
for (const dependency of Object.values(portableDependencies)) {
  if (
    sha(new Uint8Array(await Bun.file(`${root}${dependency.packagePath}`).arrayBuffer())) !==
      dependency.packageSha256 ||
    sha(new Uint8Array(await Bun.file(`${root}${dependency.entrypointPath}`).arrayBuffer())) !==
      dependency.entrypointSha256
  )
    throw Error("Portable numerical dependency changed during replay");
}
const exact = portable.filter((row) =>
  Object.values(row.comparisons).every((comparison) => comparison.exact),
);
await Bun.write(
  `${root}docs/lightkurve-pca-general-svd-closure.json`,
  JSON.stringify(
    {
      schema: 1,
      applicationSourceHashes,
      metadata: {
        portableDependencies,
        inputs,
        generatorSha256: sha(new Uint8Array(await Bun.file(import.meta.path).arrayBuffer())),
      },
      summary: {
        cases: results.length,
        portable: portable.length,
        fallback: results.length - portable.length,
        exact: exact.length,
        actual: results.filter((row) => !row.independent).length,
        independent: results.filter((row) => row.independent).length,
      },
      results,
    },
    null,
    2,
  ) + "\n",
);
console.log(
  `Complete production SVD exact ${exact.length}/${portable.length} portable controls; ${results.length - portable.length} guarded fallbacks`,
);
if (exact.length !== portable.length) {
  console.log(
    portable.filter((row) =>
      Object.values(row.comparisons).some((comparison) => !comparison.exact),
    ),
  );
  process.exitCode = 1;
}
