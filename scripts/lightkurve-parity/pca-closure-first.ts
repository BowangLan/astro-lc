/** Compare the real production first-PCA path at every internal LU/QR/SVD boundary. */
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import { Matrix } from "../../apps/web/node_modules/ml-matrix";
import { lightkurveApplicationSourceHashes } from "./parity-application-sources";
const directory = resolve(".cache/lightkurve-parity/pca-first-stage");
const sourcePath = "apps/web/src/lib/correctors/pldcorrector/pld-pca.ts";
const plan = await Bun.file(".cache/lightkurve-parity/workflows/plan.json").json();
const referenceIndex = await Bun.file(
  ".cache/lightkurve-parity/workflows/reference-index.json",
).json();
const sha = async (path: string) =>
  createHash("sha256")
    .update(new Uint8Array(await Bun.file(path).arrayBuffer()))
    .digest("hex");
const applicationSourceHashes = await lightkurveApplicationSourceHashes();
const nativeGeneratorSha256 = await sha("scripts/lightkurve-parity/pca-closure-first-reference.py");
const matrixPackagePath = "apps/web/node_modules/ml-matrix/package.json";
const matrixEntrypointPath = "apps/web/node_modules/ml-matrix/matrix.mjs";
const portableDependencies = {
  "ml-matrix": {
    version: (await Bun.file(matrixPackagePath).json()).version,
    packagePath: matrixPackagePath,
    packageSha256: await sha(matrixPackagePath),
    entrypointPath: matrixEntrypointPath,
    entrypointSha256: await sha(matrixEntrypointPath),
  },
};
let source = await Bun.file(sourcePath).text();
source = source
  .replace('"ml-matrix"', JSON.stringify(resolve("apps/web/node_modules/ml-matrix")))
  .replace(/"\.\.\/\.\.\/numerics\/([^"]+)"/g, (_m, path) =>
    JSON.stringify(resolve("apps/web/src/lib/numerics", path)),
  )
  .replace(
    'import { pcaOrthogonalMatrix } from "./pld-pca-qr";',
    `import { pcaOrthogonalMatrix as rawPcaOrthogonalMatrix } from ${JSON.stringify(resolve("apps/web/src/lib/correctors/pldcorrector/pld-pca-qr"))};`,
  )
  .replace(
    'import { pcaSingularValueDecomposition } from "./pld-pca-svd";',
    `import { pcaSingularValueDecomposition as rawPcaSvd } from ${JSON.stringify(resolve("apps/web/src/lib/correctors/pldcorrector/pld-pca-svd"))};`,
  )
  .replace(
    "export function permutedLower(matrix: Matrix): Matrix {",
    "function rawPermutedLower(matrix: Matrix): Matrix {",
  );
source += `\nfunction permutedLower(input: Matrix): Matrix {
 const output=rawPermutedLower(input); (globalThis as any).__firstTrace('lu',input,[output]); return output;
}
function pcaOrthogonalMatrix(input: Matrix): Matrix {
 const output=rawPcaOrthogonalMatrix(input); (globalThis as any).__firstTrace('qr',input,[output]); return output;
}
function pcaSingularValueDecomposition(input: Matrix) {
 const factor=rawPcaSvd(input); (globalThis as any).__firstTrace('svd',input,[factor.leftSingularVectors,factor.diagonal]); return factor;
}\n`;
const clone = resolve(directory, `production-trace-${process.pid}.ts`);
await Bun.write(clone, source);
const { randomizedPca, numpyUniformRandom } = await import(clone);
const describe = (value: Matrix | number[]) => {
  const values = value instanceof Matrix ? value.to2DArray().flat() : value;
  const data = Float64Array.from(values);
  return {
    shape: value instanceof Matrix ? [value.rows, value.columns] : [values.length],
    sha256: createHash("sha256").update(new Uint8Array(data.buffer)).digest("hex"),
  };
};
const results = [];
const onlyCase = process.argv[2];
const extraGeneratorSha256 = await sha(
  "scripts/lightkurve-parity/pca-closure-extra-stage-reference.py",
);
for (const file of await Bun.file(resolve(directory, "manifest.json")).json()) {
  const fixture = await Bun.file(file).json();
  if (onlyCase && fixture.metadata.id !== onlyCase) continue;
  if (fixture.metadata.generatorSha256 !== nativeGeneratorSha256)
    throw new Error(`Stale native internal capture: ${fixture.metadata.id}`);
  if (
    JSON.stringify(fixture.metadata.nativeEnvironment) !==
    JSON.stringify(referenceIndex.environment)
  )
    throw new Error(`Native internal capture has a different runtime: ${fixture.metadata.id}`);
  const originalPath = resolve(
    ".cache/lightkurve-parity/pld-prestage-audit",
    fixture.metadata.id + ".json",
  );
  const original = await Bun.file(originalPath).json();
  if ((await sha(originalPath)) !== fixture.metadata.fixtureSha256)
    throw Error(`Native stage audit changed: ${fixture.metadata.id}`);
  const random = numpyUniformRandom(original.config.randomSeed ?? 42);
  const uniform: number[] = [];
  const trackedRandom = () => {
    const u = random();
    uniform.push(u * 2 - 1);
    return u;
  };
  const checks: any[] = [],
    stages: any[] = [],
    additionalNativeArtifacts: any[] = [];
  let uniformExact = true;
  let outputOnlyFromStage = Number.POSITIVE_INFINITY;
  for (let stageIndex = 0; stageIndex < original.stages.length; stageIndex++) {
    let stage = fixture.stage;
    if (stageIndex > 0) {
      const extraPath = resolve(directory, `${fixture.metadata.id}.stage-${stageIndex}.json`);
      if (!(await Bun.file(extraPath).exists()) || stageIndex >= outputOnlyFromStage) {
        outputOnlyFromStage = Math.min(outputOnlyFromStage, stageIndex);
        const actualPath = resolve(
          ".cache/lightkurve-parity/pca-closure",
          `${fixture.metadata.id}.actual.json`,
        );
        const actual = await Bun.file(actualPath).json();
        if (
          actual.id !== fixture.metadata.id ||
          JSON.stringify(actual.config) !== JSON.stringify(original.config) ||
          JSON.stringify(actual.metadata.applicationSourceHashes) !==
            JSON.stringify(applicationSourceHashes) ||
          JSON.stringify(actual.metadata.portableDependencies) !==
            JSON.stringify(portableDependencies) ||
          actual.metadata.fixtureSha256 !== (await sha(originalPath)) ||
          actual.metadata.inputSha256 !== (await sha(original.inputPath)) ||
          actual.metadata.runnerSha256 !==
            (await sha("scripts/lightkurve-parity/pca-closure-run.ts"))
        )
          throw Error(`Stale later-stage production output: ${fixture.metadata.id}`);
        const actualRun = actual.runs.find((run: any) => run.mode === "actual");
        if (actualRun.stages.length !== original.stages.length)
          throw Error(`Later-stage output count differs: ${fixture.metadata.id}`);
        const actualStage = actualRun.stages[stageIndex];
        const expectedStage = original.stages[stageIndex];
        const retained = actualStage.vectors.flat(),
          expected = expectedStage.vectors.flat();
        const resultExact =
          actualStage.name ===
            (expectedStage.name === "unnamed_matrix"
              ? "pixel-input"
              : expectedStage.name.replace(/^pld_order_(\d+)$/, "pixel-order-$1")) &&
          retained.length === expected.length &&
          retained.every((value: number, index: number) => Object.is(value, expected[index]));
        if (!resultExact)
          throw Error(
            `Later-stage output differs; capture internal replay: ${fixture.metadata.id}/${stageIndex}`,
          );
        stages.push({
          index: stageIndex,
          name: expectedStage.name,
          actualStageName: actualStage.name,
          k: expectedStage.vectors.length,
          shape: [
            expectedStage.vectors[0].length,
            expectedStage.input.length / expectedStage.vectors[0].length,
          ],
          resultExact,
          kernelTraceAvailable: false,
          uniformExact: null,
          operationCount: 0,
          actualOutputSha256: describe(retained).sha256,
          nativeOutputSha256: describe(expected).sha256,
          actualArtifactPath: actualPath,
          actualArtifactSha256: await sha(actualPath),
          nativeOutputArtifactPath: originalPath,
          nativeOutputArtifactSha256: await sha(originalPath),
        });
        continue;
      }
      const extra = await Bun.file(extraPath).json();
      if (
        extra.metadata.generatorSha256 !== extraGeneratorSha256 ||
        extra.metadata.id !== fixture.metadata.id ||
        extra.metadata.sourceSha256 !== fixture.metadata.sourceSha256 ||
        JSON.stringify(extra.metadata.nativeEnvironment) !==
          JSON.stringify(referenceIndex.environment)
      )
        throw new Error(`Stale later-stage native replay: ${extraPath}`);
      stage = extra.stage;
      additionalNativeArtifacts.push({
        path: extraPath,
        sha256: await sha(extraPath),
        generatorSha256: extraGeneratorSha256,
      });
    }
    const operations: any[] = [];
    (globalThis as any).__firstTrace = (
      kind: string,
      input: Matrix,
      outputs: (Matrix | number[])[],
    ) => operations.push({ kind, input: describe(input), results: outputs.map(describe) });
    const uniformStart = uniform.length;
    const result = randomizedPca(new Matrix(stage.input), stage.center[0], stage.k, trackedRandom);
    if (operations.length !== stage.operations.length)
      throw new Error(`Kernel operation count changed: ${fixture.metadata.id}/${stageIndex}`);
    const stageChecks = operations.map((op, i) => {
      const expected = stage.operations[i];
      if (op.kind !== expected.kind)
        throw new Error(`Kernel order changed: ${fixture.metadata.id}/${stageIndex}/${i}`);
      return {
        index: checks.length + i,
        stageIndex,
        stageName: stage.name,
        kind: op.kind,
        nativeKind: expected.kind,
        inputExact: op.input.sha256 === expected.input.sha256,
        resultExact: op.results[0].sha256 === expected.results[0].sha256,
        inputShape: op.input.shape,
        actualInputSha256: op.input.sha256,
        nativeInputSha256: expected.input.sha256,
        actualOutputSha256: op.results[0].sha256,
        nativeOutputSha256: expected.results[0].sha256,
      };
    });
    const stageUniformExact =
      !stage.uniform ||
      describe(uniform.slice(uniformStart)).sha256 === describe(stage.uniform.flat()).sha256;
    uniformExact &&= stageUniformExact;
    const retained = Array.from({ length: stage.k }, (_, c) => result.vectors.getColumn(c)).flat();
    const expectedVectors = original.stages[stageIndex].vectors.flat();
    const resultExact =
      retained.length === expectedVectors.length &&
      retained.every((v, i) => Object.is(v, expectedVectors[i]));
    checks.push(...stageChecks);
    stages.push({
      index: stageIndex,
      name: stage.name,
      shape: [stage.input.length, stage.input[0].length],
      k: stage.k,
      uniformExact: stageUniformExact,
      resultExact,
      operationCount: stageChecks.length,
      kernelTraceAvailable: true,
    });
    if (stageChecks.some((op) => !op.inputExact || !op.resultExact)) break;
    if (!resultExact)
      throw new Error(
        `Unresolved final PCA product after exact kernels: ${fixture.metadata.id}/${stageIndex}`,
      );
  }
  const first = checks.find((op) => !op.inputExact || !op.resultExact);
  const allPcaStagesExact =
    !first &&
    stages.length === original.stages.length &&
    stages.every((stage) => stage.resultExact);
  const firstKernelOutput = first
    ? {
        exact: first.resultExact,
        inputExact: first.inputExact,
        actualSha256: first.actualOutputSha256,
        nativeSha256: first.nativeOutputSha256,
      }
    : null;
  const upstreamExact =
    uniformExact &&
    (first
      ? first.inputExact &&
        checks.slice(0, first.index).every((op) => op.inputExact && op.resultExact)
      : allPcaStagesExact);
  results.push({
    id: fixture.metadata.id,
    sourceSha256: fixture.metadata.sourceSha256,
    rawInputSha256: fixture.metadata.rawInputSha256,
    nativeArtifactSha256: await sha(file),
    additionalNativeArtifacts,
    referenceKey: referenceIndex.cases[fixture.metadata.id],
    referenceSha256: await sha(
      resolve(
        ".cache/lightkurve-parity/references",
        referenceIndex.cases[fixture.metadata.id] + ".json",
      ),
    ),
    config: original.config,
    firstStage: fixture.stage.name,
    shape: [fixture.stage.input.length, fixture.stage.input[0].length],
    k: fixture.stage.k,
    uniformExact,
    allPcaStagesExact,
    evaluatedPcaStages: stages.length,
    stages,
    firstDivergentPcaStage: first?.stageName ?? null,
    firstDivergentPcaStageIndex: first?.stageIndex ?? null,
    firstDivergentKernel: first
      ? `${first.kind}:${first.kind === "svd" ? "dgesdd" : first.kind === "qr" ? "dgeqrf/dorgqr" : "dgetrf"}`
      : null,
    upstreamKernelComparisonsExact: upstreamExact,
    firstDivergentOperationIndex: first?.index ?? null,
    firstKernelInputExact: first?.inputExact ?? null,
    firstKernelOutput,
    sameInputKernelOutput: firstKernelOutput,
    operations: checks,
  });
  if (results.length % 25 === 0) console.log(`PCA internal replay ${results.length}/470`);
}
for (const [path, hash] of Object.entries(applicationSourceHashes))
  if ((await sha(path)) !== hash)
    throw new Error(`Source changed during internal controls:${path}`);
await Bun.write(
  onlyCase
    ? resolve(directory, `probe-${onlyCase}.json`)
    : "docs/lightkurve-pld-first-kernel-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      matrixSha256: plan.matrixSha256,
      applicationSourceHashes,
      metadata: {
        applicationSourceHashes,
        portableDependencies,
        generatorSha256: await sha(import.meta.path),
        nativeGeneratorSha256,
        extraGeneratorSha256,
        referenceIndexSha256: await sha(".cache/lightkurve-parity/workflows/reference-index.json"),
        uniformChecksScope:
          "Only kernel-traced stages compare random draws; output-only stages record uniformExact=null.",
      },
      results,
    },
    null,
    2,
  ) + "\n",
);
const counts: Record<string, number> = {};
for (const r of results)
  counts[r.firstDivergentKernel ?? "exact"] = (counts[r.firstDivergentKernel ?? "exact"] ?? 0) + 1;
console.log(
  counts,
  "upstreamExact",
  results.filter((r) => r.upstreamKernelComparisonsExact).length,
);
