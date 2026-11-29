/** Source-bound production DDOT64 and independent native alignment controls. */
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { packedDot64 } from "../../apps/web/src/lib/numerics/blas/blas-packed-dot";
import { packedContiguousDot } from "./centroid-closure-packed-dot";
const paths = [
  "apps/web/src/lib/numerics/blas/blas-packed-dot.ts",
  "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts",
  "scripts/lightkurve-parity/centroid-closure-packed-dot.ts",
  "scripts/lightkurve-parity/centroid-closure-packed-dot-reference.py",
  "scripts/lightkurve-parity/centroid-closure-ddot-disassemble.py",
  "scripts/lightkurve-parity/packed-dot64-fixtures.py",
  "scripts/lightkurve-parity/packed-dot64-validate.ts",
];
const sha = async (path: string) =>
  createHash("sha256")
    .update(await readFile(path))
    .digest("hex");
const sourceHashes = Object.fromEntries(
  await Promise.all(paths.map(async (p) => [p, await sha(p)])),
);
const originalPath = ".cache/lightkurve-parity/contiguous-dot-native.json";
const offsetPath = ".cache/lightkurve-parity/packed-dot-alignment-native.json";
const original = await Bun.file(originalPath).json();
const offsets = await Bun.file(offsetPath).json();
const bases = new Map<string, any>(offsets.bases.map((row: any) => [row.id, row]));
const failures: any[] = [];
let originalExact = 0,
  shiftedExact = 0,
  productionCases = 0,
  productionExact = 0;
const uniqueProductionValues = new Set<string>();
function production(id: string, a: number[], b: number[], expected: number) {
  productionCases++;
  uniqueProductionValues.add(
    createHash("sha256")
      .update(JSON.stringify([a, b]))
      .digest("hex"),
  );
  const value = packedDot64(a, b);
  if (value === expected) productionExact++;
  else failures.push({ id, family: "production-canonical64", actual: value, expected });
}
for (const row of original.cases) {
  const value = packedContiguousDot(row.a, row.b, 2);
  if (value === row.expected) originalExact++;
  else
    failures.push({
      id: row.id,
      family: "original-diagnostic",
      actual: value,
      expected: row.expected,
    });
  if (row.a.length === 64) production(row.id, row.a, row.b, row.expected);
}
const alignmentResults = new Map<string, Map<number, number>>();
for (const row of offsets.results) {
  const base = bases.get(row.id)!;
  const prefix = row.rightAlignment16 === 0 ? 2 : 1;
  const value = packedContiguousDot(base.a, base.b, prefix);
  if (value === row.expected) shiftedExact++;
  else
    failures.push({
      id: row.id,
      family: "offset-diagnostic",
      alignment16: row.rightAlignment16,
      actual: value,
      expected: row.expected,
    });
  const alignments = alignmentResults.get(row.id) ?? new Map<number, number>();
  const previous = alignments.get(row.rightAlignment16);
  if (previous !== undefined && previous !== row.expected) {
    failures.push({ id: row.id, family: "unexpected-same-alignment-variation" });
  }
  alignments.set(row.rightAlignment16, row.expected);
  alignmentResults.set(row.id, alignments);
  if (base.a.length === 64 && row.rightAlignment16 === 0)
    production(row.id, base.a, base.b, row.expected);
}
for (const path of paths)
  if ((await sha(path)) !== sourceHashes[path])
    throw new Error(`Source changed during validation: ${path}`);
const counts = {
  productionCanonical64Cases: productionCases,
  productionCanonical64Exact: productionExact,
  productionUniqueValuePairs: uniqueProductionValues.size,
  originalDiagnosticCases: original.cases.length,
  originalDiagnosticExact: originalExact,
  sameValueOffsetDiagnosticCases: offsets.results.length,
  sameValueOffsetDiagnosticExact: shiftedExact,
  sameValuePairs: offsets.bases.length,
  pairsWhoseResultChangesWithRhsAlignment16: [...alignmentResults.values()].filter(
    (m) => m.get(0) !== m.get(8),
  ).length,
};
const inspectionPath = ".cache/lightkurve-parity/ddot-inspection-receipt.json";
await Bun.write(
  "docs/lightkurve-packed-dot-closure.json",
  JSON.stringify(
    {
      schemaVersion: 1,
      comparison: "Exact numerical equality; no tolerance; signed zeros numerically equal",
      sourceHashes,
      nativeReferenceHashes: {
        [originalPath]: await sha(originalPath),
        [offsetPath]: await sha(offsetPath),
      },
      nativeMetadata: offsets.metadata,
      nativeInspection: (await Bun.file(inspectionPath).exists())
        ? await Bun.file(inspectionPath).json()
        : null,
      counts,
      productionScope:
        "Exactly64 values per operand, interpreted as independently packed native buffers whose RHS starts on a16-byte boundary. JavaScript physical memory addresses do not select the arithmetic.",
      diagnosticScope:
        "Independent native64/128 dots, plus identical values at all8 left and8 right double offsets. Diagnostic prefix1 is selected only for RHS native pointer8mod16; prefix2 for pointer0mod16. No extra measured variation within an alignment16 class, despite all64-byte positions being exercised.",
      arithmeticOrigin:
        "Read-only inspection of cblas_ddot's native contiguous-increment1 path. Separate prefix/tail products seed four SIMD register pairs;8-wide FMA groups, intermediate merge, final4/2-term updates, then horizontal reduction. Implementation contains no native code bytes, target values, or fitted corrections.",
      failures,
    },
    null,
    2,
  ) + "\n",
);
console.log(JSON.stringify({ counts, failures: failures.length }));
if (failures.length) process.exitCode = 1;
