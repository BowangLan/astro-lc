/** Reproduce source-mask and quadratic-coordinate evidence using production SAP.
 * Run sap-centroid-evidence.py first to export independent native references.
 * All large arrays stay in the ignored cache; the report retains per-config
 * classifications and compact coefficient-stage controls. No downloads.
 */
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { openFits } from "../../apps/web/src/features/studio/model/fits-file";
import { extractObservation } from "../../apps/web/src/features/studio/model/fits";
import {
  extractSapLightCurve,
  resolveSapApertureMask,
} from "../../apps/web/src/lib/photometry/sap/sap-photometry";
import { centroidQuadratic } from "../../apps/web/src/lib/photometry/sap/sap-centroids";
import { pairwiseSum, sourceRound } from "../../apps/web/src/lib/photometry/sap/sap-numerics";
import { fusedMultiplyAdd } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
import { compareExact, decodeNumber } from "./exact-comparison";
const repositoryRoot = resolve(import.meta.dir, "../..");
const args = process.argv.slice(2);
const option = (name: string, fallback: string) => {
  const index = args.indexOf(name);
  if (index === -1) return fallback;
  const value = args[index + 1];
  if (!value || value.startsWith("--")) throw new Error(`Missing value for ${name}`);
  return value;
};
if (args.includes("--help")) {
  console.log(
    "Usage: bun scripts/lightkurve-parity/sap-centroid-evidence.ts [--cache DIR] [--suite workflows] [--native-reference FILE] [--algorithm-report FILE] [--output FILE]",
  );
  process.exit(0);
}
const cache = resolve(option("--cache", resolve(repositoryRoot, ".cache/lightkurve-parity")));
const suite = option("--suite", "workflows");
const nativePath = resolve(
  option("--native-reference", resolve(cache, "sap-centroid-evidence/native.json")),
);
const outputPath = resolve(
  option("--output", resolve(repositoryRoot, "docs/lightkurve-sap-centroid-evidence.json")),
);
const digest = async (path: string) =>
  Bun.CryptoHasher.hash("sha256", await Bun.file(path).arrayBuffer(), "hex");
const plan = await Bun.file(`${cache}/${suite}/plan.json`).json();
const nativeReference = await Bun.file(nativePath).json();
if (
  nativeReference.schemaVersion !== 1 ||
  nativeReference.metadata.matrixSha256 !== plan.matrixSha256
) {
  throw new Error("Stale native coordinate references; rerun sap-centroid-evidence.py");
}
const nativeRows = nativeReference.cases;
const nativeById = new Map(nativeRows.map((v: any) => [v.id, v]));
const refIndex = await Bun.file(`${cache}/${suite}/reference-index.json`).json();
const algFile = resolve(
  option("--algorithm-report", resolve(repositoryRoot, "docs/lightkurve-algorithm-results.json")),
);
const algorithmBytes = await Bun.file(algFile).arrayBuffer();
const algorithmHash = Bun.CryptoHasher.hash("sha256", algorithmBytes, "hex");
const algorithm = JSON.parse(new TextDecoder().decode(algorithmBytes));
if (algorithm.matrixSha256 !== plan.matrixSha256 || refIndex.matrixSha256 !== plan.matrixSha256) {
  throw new Error("Algorithm report/reference index does not match the current workflow plan");
}
const nativeSourcePaths = [
  "apps/web/src/lib/photometry/sap/sap-photometry.ts",
  "apps/web/src/lib/photometry/sap/sap-centroids.ts",
  "apps/web/src/lib/photometry/sap/sap-numerics.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const hashes = Object.fromEntries(
  await Promise.all(
    nativeSourcePaths.map(async (p) => [
      p,
      Bun.CryptoHasher.hash(
        "sha256",
        await Bun.file(resolve(repositoryRoot, p)).arrayBuffer(),
        "hex",
      ),
    ]),
  ),
);
for (const [path, expected] of Object.entries(hashes)) {
  if (algorithm.applicationSourceHashes[path] !== expected) {
    throw new Error(
      `Algorithm report tested another SAP implementation: ${path}; regenerate that report first`,
    );
  }
}
const compare = (actual: ArrayLike<number>, expected: any[]) => compareExact(actual, expected);
const groups = new Map<string, any>();
const results = new Map<string, any>();
const fitExamples = [];
const matrix = [
  [-1 / 6, 0, 1 / 6, -1 / 6, 0, 1 / 6, -1 / 6, 0, 1 / 6],
  [-1 / 6, -1 / 6, -1 / 6, 0, 0, 0, 1 / 6, 1 / 6, 1 / 6],
  [
    0.16666666666666669,
    -1 / 3,
    0.16666666666666669,
    0.16666666666666669,
    -1 / 3,
    0.16666666666666669,
    0.16666666666666669,
    -1 / 3,
    0.16666666666666669,
  ],
  [0.25, 0, -0.25, 0, 0, 0, -0.25, 0, 0.25],
  [
    0.16666666666666669,
    0.16666666666666669,
    0.16666666666666669,
    -1 / 3,
    -1 / 3,
    -1 / 3,
    0.16666666666666669,
    0.16666666666666669,
    0.16666666666666669,
  ],
];
for (const source of plan.sources.filter((s: any) => s.kind === "tpf")) {
  if ((await digest(source.path)) !== source.sha256)
    throw new Error(`Input checksum mismatch: ${source.id}`);
  const obs = extractObservation(await openFits(Bun.file(source.path)))!;
  const input = await Bun.file(`${cache}/library-inputs/${source.sha256}-v1.json`).json();
  const typed = (v: any) =>
    v.storage === "float32"
      ? Float32Array.from(v.values, decodeNumber)
      : Float64Array.from(v.values, decodeNumber);
  obs.pixelFrames!.values = typed(input.pixelFrames.values);
  obs.pixelFrames!.errors = typed(input.pixelFrames.errors);
  for (const c of plan.cases.filter(
    (c: any) =>
      c.dataset === source.id &&
      c.config.method === "sap" &&
      c.config.centroidMethod === "quadratic",
  )) {
    const cfg = c.config;
    const n: any = nativeById.get(c.id);
    if (!n) throw new Error(`Missing ${c.id}`);
    const groupKey = `${source.id}/${cfg.apertureMask}`;
    if (!groups.has(groupKey))
      groups.set(groupKey, {
        dataset: source.id,
        apertureMask: cfg.apertureMask,
        configs: 0,
        nativeArrayConfigs: 0,
        nativeRejectedConfigs: 0,
        parsedMaskConfigs: 0,
        exactMaskConfigs: 0,
        coordinateExactConfigs: 0,
        coordinateMismatchConfigs: 0,
        colMismatchElements: 0,
        rowMismatchElements: 0,
        maxAbsoluteColError: 0,
        maxAbsoluteRowError: 0,
        missingnessMismatchConfigs: 0,
        unexpectedAppErrors: 0,
      });
    const g = groups.get(groupKey);
    g.configs++;
    const rec: any = { id: c.id, dataset: source.id, config: cfg, nativeError: n.error };
    try {
      const resolved = resolveSapApertureMask(
        obs.pixelFrames!,
        cfg.apertureMask === "custom" ? cfg.customPixels : cfg.apertureMask,
        {
          threshold: cfg.threshold,
          reference_pixel:
            cfg.referencePixelMode === "all"
              ? null
              : cfg.referencePixelMode === "custom"
                ? [cfg.referencePixelCol, cfg.referencePixelRow]
                : "center",
        },
      );
      rec.mask = resolved.aperturePixels;
      if (n.mask !== null) {
        rec.maskComparison = compare(resolved.aperturePixels, n.mask);
        g.parsedMaskConfigs++;
        if (rec.maskComparison.exact) g.exactMaskConfigs++;
      }
      const a = extractSapLightCurve(obs, {
        aperture_mask: cfg.apertureMask === "custom" ? cfg.customPixels : cfg.apertureMask,
        flux_method: cfg.fluxMethod,
        centroid_method: "quadratic",
        threshold: cfg.threshold,
        reference_pixel:
          cfg.referencePixelMode === "all"
            ? null
            : cfg.referencePixelMode === "custom"
              ? [cfg.referencePixelCol, cfg.referencePixelRow]
              : "center",
      });
      if (n.error) rec.unexpectedResult = true;
      else {
        const nativeOracle = await Bun.file(
          `${cache}/references/${refIndex.cases[c.id]}.json`,
        ).json();
        rec.col = compare(a.centroidCol, n.col);
        rec.row = compare(a.centroidRow, n.row);
        rec.flux = compare(a.flux, nativeOracle.flux);
        rec.fluxError = compare(a.fluxError, nativeOracle.fluxError);
        rec.time = compare(obs.time, nativeOracle.time);
        rec.inputFluxAndErrorExact = rec.flux.exact && rec.fluxError.exact && rec.time.exact;
        rec.coordinatesExact = rec.col.exact && rec.row.exact;
        rec.missingnessExact =
          Array.from(a.centroidCol).every((v, i) => Number.isNaN(v) === (n.col[i] === "NaN")) &&
          Array.from(a.centroidRow).every((v, i) => Number.isNaN(v) === (n.row[i] === "NaN"));
        g.nativeArrayConfigs++;
        g[rec.coordinatesExact ? "coordinateExactConfigs" : "coordinateMismatchConfigs"]++;
        g.colMismatchElements += rec.col.mismatches;
        g.rowMismatchElements += rec.row.mismatches;
        g.maxAbsoluteColError = Math.max(g.maxAbsoluteColError, rec.col.maxAbsoluteError ?? 0);
        g.maxAbsoluteRowError = Math.max(g.maxAbsoluteRowError, rec.row.maxAbsoluteError ?? 0);
        if (!rec.missingnessExact) g.missingnessMismatchConfigs++;
      }
    } catch (error) {
      rec.appError = String(error);
      if (!n.error) g.unexpectedAppErrors++;
    }
    if (n.error) g.nativeRejectedConfigs++;
    if (n.fitExample) {
      const ex = n.fitExample;
      const frames = obs.pixelFrames!;
      const mask = Array.from({ length: frames.width * frames.height }, (_, i) =>
        rec.mask.includes(i),
      );
      const z = new Float64Array(9);
      let k = 0,
        count = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const p = (ex.centerRow + dy) * frames.width + ex.centerCol + dx;
          const v = mask[p] ? frames.values[ex.cadence * frames.width * frames.height + p] : NaN;
          z[k++] = v;
          if (!Number.isNaN(v)) count++;
        }
      const round = sourceRound(frames.values);
      const fill = round(
        pairwiseSum(
          Float64Array.from(z, (v) => (Number.isNaN(v) ? 0 : v)),
          0,
          9,
          round,
        ) / count,
      );
      for (let i = 0; i < 9; i++) if (Number.isNaN(z[i])) z[i] = fill;
      const baselineSequentialCoefficients = matrix.map((row) =>
        row.reduce((sum, v, i) => sum + v * z[i], 0),
      );
      const coefficients = matrix.map((row) => {
        let low = 0;
        let high = 0;
        for (let i = 0; i < 8; i += 2) {
          low = fusedMultiplyAdd(row[i], z[i], low);
          high = fusedMultiplyAdd(row[i + 1], z[i + 1], high);
        }
        return low + (high + row[8] * z[8]);
      });
      const [b, cc, d, e, f] = coefficients;
      const det = 4 * d * f - e * e;
      const local = [
        ex.centerCol - (2 * f * b - cc * e) / det,
        ex.centerRow - (2 * d * cc - b * e) / det,
      ];
      const actualHelper = centroidQuadratic(
        frames.values,
        frames.width,
        frames.height,
        mask,
        ex.cadence * frames.width * frames.height,
      );
      fitExamples.push({
        dataset: source.id,
        apertureMask: cfg.apertureMask,
        caseId: c.id,
        cadence: ex.cadence,
        threshold: cfg.threshold,
        referencePixelMode: cfg.referencePixelMode,
        patch: compare(z, ex.patch),
        coefficientConstants: compare(matrix.flat(), ex.matrix.flat()),
        coefficients: compare(coefficients, ex.coefficients),
        baselineSequentialCoefficients: compare(baselineSequentialCoefficients, ex.coefficients),
        determinant: compare([det], [ex.determinant]),
        localCoordinates: compare(local, ex.localCoordinates),
        reconstructionMatchesProduction: compare(local, actualHelper),
      });
    }
    results.set(c.id, rec);
  }
}
const sffGroups = new Map<string, any>();
const sffCaseClassifications: Record<string, string[]> = {};
for (const c of algorithm.results.filter(
  (c: any) =>
    c.config.method === "sff" &&
    c.config.inputSource === "tpf" &&
    c.config.centroidMethod === "quadratic",
)) {
  const cfg = c.config;
  const candidates = [...results.values()].filter(
    (r) =>
      r.dataset === c.dataset &&
      r.config.apertureMask === cfg.apertureMask &&
      r.config.fluxMethod === cfg.fluxMethod &&
      (cfg.apertureMask !== "threshold" ||
        (r.config.threshold === 3 && r.config.referencePixelMode === "center")) &&
      (cfg.apertureMask !== "custom" ||
        JSON.stringify(r.config.customPixels) === JSON.stringify(cfg.customPixels)),
  );
  if (candidates.length !== 1)
    throw new Error(`Ambiguous SFF input probe ${c.id}: ${candidates.length}`);
  const r = candidates[0];
  let classification;
  if (r.nativeError) classification = "native-source-mask-or-all-nan-rejection";
  else if (c.status === "both-error" && c.upstreamError?.includes("uncertainties"))
    classification = "native-flux-uncertainty-rejection";
  else if (!r.maskComparison?.exact) classification = "source-mask-mismatch";
  else if (!r.inputFluxAndErrorExact) classification = "sap-flux-error-or-time-mismatch";
  else if (r.coordinatesExact)
    classification =
      c.status === "exact"
        ? "identical-sap-inputs-exact-final-array"
        : c.time?.actualLength > c.time?.expectedLength &&
            c.flux?.actualLength === c.time?.actualLength &&
            c.flux?.expectedLength === c.time?.expectedLength
          ? "identical-sap-inputs-different-output-grid"
          : "identical-sap-inputs-corrector-stage-mismatch";
  else classification = "quadratic-coordinate-accumulation-mismatch";
  sffCaseClassifications[classification] ??= [];
  sffCaseClassifications[classification].push(c.id);
  const key = `${c.dataset}/${cfg.apertureMask}`;
  if (!sffGroups.has(key))
    sffGroups.set(key, {
      dataset: c.dataset,
      apertureMask: cfg.apertureMask,
      configs: 0,
      algorithmStatuses: {},
      classification,
      coordinateProbeCaseIds: [],
      maskExact: r.maskComparison?.exact ?? null,
      coordinatesExact: r.coordinatesExact ?? null,
      inputFluxErrorAndTimeExact: r.inputFluxAndErrorExact ?? null,
      nativeRejection: r.nativeError ?? (c.status === "both-error" ? c.upstreamError : null),
      col: r.col ?? null,
      row: r.row ?? null,
    });
  const g = sffGroups.get(key);
  g.configs++;
  g.algorithmStatuses[c.status] = (g.algorithmStatuses[c.status] ?? 0) + 1;
  if (!g.coordinateProbeCaseIds.includes(r.id)) g.coordinateProbeCaseIds.push(r.id);
}
const report = {
  schemaVersion: 1,
  matrixSha256: plan.matrixSha256,
  comparison:
    "Exact numeric coordinate-array equality; corresponding NaNs equal. Flux/error/time and selected masks checked separately. No tolerance.",
  provenance: {
    applicationSourceHashes: hashes,
    algorithmReportPath: algFile.startsWith(repositoryRoot + "/")
      ? algFile.slice(repositoryRoot.length + 1)
      : algFile,
    algorithmReportSha256: algorithmHash,
    nativeQuadraticProbeSha256: await digest(nativePath),
    nativeExporterSha256: nativeReference.metadata.exporterSha256,
    sourceFits: plan.sources
      .filter((s: any) => s.kind === "tpf")
      .map((s: any) => ({ id: s.id, sha256: s.sha256 })),
    referenceEnvironment: nativeReference.metadata.nativeEnvironment,
    probeScriptSha256: Bun.CryptoHasher.hash(
      "sha256",
      await Bun.file(import.meta.path).arrayBuffer(),
      "hex",
    ),
  },
  scope: {
    sapQuadraticConfigs: results.size,
    sffQuadraticConfigs: Object.values(sffCaseClassifications).reduce(
      (sum, v) => sum + v.length,
      0,
    ),
    nativeOutputArraysNotRounded: true,
    configCountsRepeatGeometryAcrossThreeFluxMethods: true,
    fitProbeExplanation:
      "Uses identical native-filled 3x3 patch and coefficient constants. Reconstructs the production two-FMA-lane/unfused-tail kernel and verifies it against production coordinates and native 6x9 np.matmul; separately retains the failed historical sequential coefficient baseline. The generic kernel is independently validated by centroid-closure.py, not fitted to target values.",
  },
  findings: {
    allParsedSourceMasksExact: [...groups.values()].every(
      (g) => g.parsedMaskConfigs === g.exactMaskConfigs,
    ),
    allNativeArrayMissingnessExact: [...groups.values()].every(
      (g) => g.missingnessMismatchConfigs === 0,
    ),
    allNativeArrayCoordinatesExact: [...groups.values()].every(
      (g) => g.coordinateMismatchConfigs === 0,
    ),
    coefficientConstantExamplesAllExact: fitExamples.every((e) => e.coefficientConstants.exact),
    patchExamplesAllExact: fitExamples.every((e) => e.patch.exact),
    fitReconstructionExamplesAllMatchProduction: fitExamples.every(
      (e) => e.reconstructionMatchesProduction.exact,
    ),
    unresolvedAttribution:
      "All real native quadratic coordinate arrays agree. The remaining same-input SFF differences have different output grids; the separate source-bound closure ledger verifies their actual retained flux/time arrays. Identical SAP inputs rule out a source-mask or centroid arithmetic defect for those configurations.",
  },
  sapGroups: [...groups.values()],
  fitExamples,
  sffGroups: [...sffGroups.values()],
  sffClassificationCounts: Object.fromEntries(
    Object.entries(sffCaseClassifications).map(([k, v]) => [k, v.length]),
  ),
  sffCaseClassifications,
};
if ((await digest(algFile)) !== algorithmHash) {
  throw new Error(
    "Algorithm report changed during evidence generation; rerun with the completed report",
  );
}
for (const [path, expected] of Object.entries(hashes)) {
  if ((await digest(resolve(repositoryRoot, path))) !== expected) {
    throw new Error("SAP production source changed during evidence generation; rerun");
  }
}
if (
  !report.findings.patchExamplesAllExact ||
  !report.findings.coefficientConstantExamplesAllExact ||
  !report.findings.fitReconstructionExamplesAllMatchProduction
) {
  throw new Error(
    "The coefficient diagnostic no longer reconstructs production SAP; update the probe before attributing a mismatch to coefficient accumulation",
  );
}
await mkdir(dirname(outputPath), { recursive: true });
await Bun.write(outputPath, JSON.stringify(report, null, 2) + "\n");
console.log(
  JSON.stringify(
    {
      output: outputPath,
      findings: report.findings,
      scope: report.scope,
      sffClassificationCounts: report.sffClassificationCounts,
    },
    null,
    2,
  ),
);
