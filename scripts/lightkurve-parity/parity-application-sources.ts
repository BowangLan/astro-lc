/** The same application source domain used by the full workflow runner. */
export async function lightkurveApplicationSourceHashes(): Promise<Record<string, string>> {
  const paths = [
    "apps/web/src/features/studio/model/fits-file.ts",
    "apps/web/src/features/studio/model/fits.ts",
    "apps/web/src/features/studio/workers/layer-extraction.worker.ts",
    "apps/web/src/features/studio/model/light-curve-layer.ts",
    "apps/web/src/features/studio/model/layer-constraints.ts",
  ];
  for (const directory of [
    "photometry/sap",
    "correctors/pldcorrector",
    "correctors/sffcorrector",
    "numerics/ieee754",
    "numerics/blas",
    "numerics/lapack",
  ]) {
    for await (const path of new Bun.Glob(`apps/web/src/lib/${directory}/*.ts`).scan())
      paths.push(path);
  }
  return Object.fromEntries(
    await Promise.all(
      paths
        .sort()
        .map(async (path) => [
          path,
          Bun.CryptoHasher.hash("sha256", await Bun.file(path).arrayBuffer(), "hex"),
        ]),
    ),
  );
}

/** Input adapters, enumeration, and comparison are a separate provenance domain. */
export async function lightkurveHarnessSourceHashes(): Promise<Record<string, string>> {
  const paths = [
    "bun.lock",
    "scripts/lightkurve-parity/run.ts",
    "scripts/lightkurve-parity/algorithm-worker.ts",
    "scripts/lightkurve-parity/exact-comparison.ts",
    "scripts/lightkurve-parity/parity-matrix.ts",
    "scripts/lightkurve-parity/parity-application-sources.ts",
    "scripts/lightkurve-parity/library-inputs.py",
    "scripts/lightkurve-parity/reference.py",
  ];
  return Object.fromEntries(
    await Promise.all(
      paths
        .sort()
        .map(async (path) => [
          path,
          Bun.CryptoHasher.hash("sha256", await Bun.file(path).arrayBuffer(), "hex"),
        ]),
    ),
  );
}
