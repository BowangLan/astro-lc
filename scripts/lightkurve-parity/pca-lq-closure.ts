/** Source-bound economic-LQ replay against immutable native arrays. */
import { createHash } from "node:crypto";
import { pcaLqFactorization } from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-lq";
import { lightkurveApplicationSourceHashes } from "./parity-application-sources";
const root = new URL("../../", import.meta.url).pathname;
const sha = (value: Uint8Array) => createHash("sha256").update(value).digest("hex");
const compare = (a: unknown, b: unknown): number =>
  Array.isArray(a)
    ? a.reduce((sum, value, index) => sum + compare(value, (b as unknown[])[index]), 0)
    : Number(a !== b);
const sourceHashes = await lightkurveApplicationSourceHashes();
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
const inputs: { path: string; sha256: string }[] = [];
const results: unknown[] = [];
async function check(path: string, independent: boolean) {
  const file = Bun.file(`${root}${path}`);
  inputs.push({ path, sha256: sha(new Uint8Array(await file.arrayBuffer())) });
  const json = await file.json();
  for (const c of independent ? json.cases : [json]) {
    if (c.route !== "lq" || c.expectedPortable === false) continue;
    const result = pcaLqFactorization(c.input);
    const comparisons = Object.fromEntries(
      ["packed", "tau", "orthogonal"].map((field) => [
        field,
        {
          exact:
            result !== null &&
            compare(result[field as keyof typeof result], c.reduction[field]) === 0,
        },
      ]),
    );
    if (!Object.values(comparisons).every((entry) => entry.exact))
      throw Error(`LQ mismatch: ${c.id}`);
    results.push({ id: c.id ?? c.metadata.inputSha256, independent, comparisons });
  }
}
for (const row of manifest) if (row.route === "lq") await check(row.path, false);
await check(".cache/lightkurve-parity/pca-general-svd/independent.json", true);
if (JSON.stringify(sourceHashes) !== JSON.stringify(await lightkurveApplicationSourceHashes()))
  throw Error("Application sources changed during LQ replay");
await Bun.write(
  `${root}docs/lightkurve-pca-lq-closure.json`,
  JSON.stringify(
    {
      schema: 1,
      applicationSourceHashes: sourceHashes,
      metadata: {
        portableDependencies,
        inputs,
        generatorSha256: sha(new Uint8Array(await Bun.file(import.meta.path).arrayBuffer())),
      },
      summary: { cases: results.length, exact: results.length },
      results,
    },
    null,
    2,
  ) + "\n",
);
console.log(`Economic LQ exact ${results.length}/${results.length}`);
