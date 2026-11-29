/** Same-input native small-bidiagonal SVD controls; no astronomy I/O. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import {
  pcaBidiagonalQrSvd as bidiagonalSvd,
  pcaSmallBidiagonalSvd as bidiagonalSmallDivideConquer,
  pcaBidiagonalRotation as rotation,
  pcaTriangularSingularValues as triangularValues,
} from "../../apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd";

const sourcePaths = [
  "scripts/lightkurve-parity/centroid-closure-bdsqr.ts",
  "scripts/lightkurve-parity/centroid-closure-bdsqr-reference.py",
  "scripts/lightkurve-parity/centroid-closure-bdsqr-alignment-reference.py",
  "scripts/lightkurve-parity/pca-bidiagonal-svd-validate.ts",
  "scripts/lightkurve-parity/pca-general-svd-reference.py",
  "scripts/lightkurve-parity/pca-bidiagonal-svd-fixtures.py",
  "apps/web/tests/pca-bidiagonal-svd.test.ts",
  "apps/web/tests/fixtures/pca-bidiagonal-svd-reference.json",
  "apps/web/src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
];
const sha = async (path: string) =>
  createHash("sha256")
    .update(await readFile(path))
    .digest("hex");
const sourceHashes = Object.fromEntries(
  await Promise.all(sourcePaths.map(async (path) => [path, await sha(path)])),
);
const independentPath = ".cache/lightkurve-parity/bdsqr-independent-newlapack-native.json";
const actualPath = ".cache/lightkurve-parity/pca-general-svd/leaves.json";
const alignmentPath = ".cache/lightkurve-parity/pca-general-svd/bidiagonal-alignment-native.json";
const nativeReferenceHashes = Object.fromEntries(
  await Promise.all(
    [independentPath, actualPath, alignmentPath].map(async (path) => [path, await sha(path)]),
  ),
);
const independent = await Bun.file(independentPath).json();
const actual = await Bun.file(actualPath).json();
const alignment = await Bun.file(alignmentPath).json();
const different = (a: any, b: any): number =>
  Array.isArray(a)
    ? a.reduce((sum: number, value: any, index: number) => sum + different(value, b[index]), 0)
    : Number(a !== b);
const hashArray = (value: any) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const comparisons: any[] = [];
const failures: any[] = [];
function compare(
  id: string,
  family: string,
  shape: number,
  computed: any,
  expected: any,
  owners?: any,
  layout?: any,
) {
  const row = {
    id,
    family,
    shape,
    owners,
    layout,
    diagonalDifferent: different(computed.diagonal, expected.diagonal),
    leftDifferent: different(computed.left, expected.left),
    rightTransposeDifferent: different(computed.rightTranspose, expected.rightTranspose),
    nativeInfo: expected.info ?? 0,
    expectedArraySha256: hashArray([expected.diagonal, expected.left, expected.rightTranspose]),
    actualArraySha256: hashArray([computed.diagonal, computed.left, computed.rightTranspose]),
  };
  comparisons.push(row);
  if (row.diagonalDifferent || row.leftDifferent || row.rightTransposeDifferent || row.nativeInfo)
    failures.push(row);
}
let exactRotations = 0,
  exactTriangularValues = 0;
for (const row of independent.helpers) {
  if (!different(rotation(row.f, row.g), row.rotation)) exactRotations++;
  else
    failures.push({
      family: "DLARTG",
      input: [row.f, row.g],
      expected: row.rotation,
      actual: rotation(row.f, row.g),
    });
  if (!different(triangularValues(row.f, row.g, row.h), row.singular)) exactTriangularValues++;
  else
    failures.push({
      family: "DLAS2",
      input: [row.f, row.g, row.h],
      expected: row.singular,
      actual: triangularValues(row.f, row.g, row.h),
    });
}
for (const row of independent.cases) {
  compare(
    row.id,
    "independent-DBDSQR",
    row.d.length,
    bidiagonalSvd(row.d, row.e, row.uplo),
    row.expected,
  );
  if (row.expectedSmallDivideConquer)
    compare(
      row.id,
      "independent-small-DBDSDC",
      row.d.length,
      bidiagonalSmallDivideConquer(row.d, row.e, row.uplo),
      row.expectedSmallDivideConquer,
    );
}
for (const row of actual.cases)
  compare(
    row.id,
    "actual-small-DBDSDC",
    row.n,
    bidiagonalSmallDivideConquer(row.diagonal, row.offdiagonal, row.uplo),
    { diagonal: row.expectedDiagonal, left: row.expectedU, rightTranspose: row.expectedVt },
    row.owners,
  );
const bases = new Map<string, any>(alignment.bases.map((row: any) => [row.id, row]));
for (const row of alignment.results) {
  const base = bases.get(row.id)!;
  const layout = {
    leftAlignment: row.leftAlignment,
    rightAlignment: row.rightAlignment,
    leftLeadingDimension: row.leftLeadingDimension,
  };
  compare(
    `${row.id}@L${row.leftAlignment}R${row.rightAlignment}D${row.leftLeadingDimension}`,
    `${base.family}-aligned-small-DBDSDC`,
    base.d.length,
    bidiagonalSmallDivideConquer(base.d, base.e, base.uplo, layout),
    row,
    undefined,
    layout,
  );
}
for (const path of sourcePaths)
  if ((await sha(path)) !== sourceHashes[path])
    throw new Error(`Source changed during validation: ${path}`);
for (const [path, hash] of Object.entries(nativeReferenceHashes))
  if ((await sha(path)) !== hash) throw new Error(`Reference changed during validation: ${path}`);
const counts = {
  independentRotations: independent.helpers.length,
  exactIndependentRotations: exactRotations,
  independentTriangularValues: independent.helpers.length,
  exactIndependentTriangularValues: exactTriangularValues,
  independentBdsqrArrays: comparisons.filter((r) => r.family === "independent-DBDSQR").length,
  exactIndependentBdsqrArrays: comparisons.filter(
    (r) =>
      r.family === "independent-DBDSQR" &&
      !r.diagonalDifferent &&
      !r.leftDifferent &&
      !r.rightTransposeDifferent,
  ).length,
  independentSmallBdsdcArrays: comparisons.filter((r) => r.family === "independent-small-DBDSDC")
    .length,
  exactIndependentSmallBdsdcArrays: comparisons.filter(
    (r) =>
      r.family === "independent-small-DBDSDC" &&
      !r.diagonalDifferent &&
      !r.leftDifferent &&
      !r.rightTransposeDifferent,
  ).length,
  actualSmallBdsdcArrays: comparisons.filter((r) => r.family === "actual-small-DBDSDC").length,
  exactActualSmallBdsdcArrays: comparisons.filter(
    (r) =>
      r.family === "actual-small-DBDSDC" &&
      !r.diagonalDifferent &&
      !r.leftDifferent &&
      !r.rightTransposeDifferent,
  ).length,
  alignmentBaseFixtures: alignment.bases.length,
  alignedNativeCases: alignment.results.length,
  exactAlignedNativeCases: comparisons.filter(
    (r) =>
      r.family.includes("-aligned-") &&
      !r.diagonalDifferent &&
      !r.leftDifferent &&
      !r.rightTransposeDifferent,
  ).length,
};
await Bun.write(
  "docs/lightkurve-pca-bidiagonal-svd-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      comparison:
        "Exact numerical equality of every U/S/VT value; no tolerance; signed zeros numerically equal",
      implementation:
        "Production numerical module: pcaBidiagonalQrSvd and pcaSmallBidiagonalSvd; no corrector routing claim in this kernel receipt",
      sourceHashes,
      nativeReferenceHashes,
      nativeMetadata: {
        independent: independent.metadata,
        actual: actual.nativeEnvironment,
        alignment: alignment.metadata,
      },
      nativeBinding:
        "Accelerate $NEWLAPACK, matching SciPy's pinned reference binding; legacy underscore symbols are not substituted",
      counts,
      comparisons,
      failures,
    },
    null,
    2,
  ) + "\n",
);
console.log(JSON.stringify({ counts, failures: failures.length }));
if (failures.length) process.exitCode = 1;
