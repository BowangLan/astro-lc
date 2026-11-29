/** Compare the shared software FMA to independent platform-libc reference bits.
 * Generate the ignored input using generate-fma-reference.py; no network/data
 * downloads are involved. This deliberately does not accept rounded agreement.
 */
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fusedMultiplyAdd } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";

type ReferenceCase = [category: string, a: string, b: string, c: string, expected: string];
interface Reference {
  schemaVersion: number;
  metadata: { casesSha256: string; [field: string]: unknown };
  cases: ReferenceCase[];
}

const root = resolve(import.meta.dir, "../..");
let input = resolve(root, ".cache/lightkurve-parity/fma-validation/cases.json");
let output = resolve(root, ".cache/lightkurve-parity/fma-validation/report.json");
const args = process.argv.slice(2);
for (let i = 0; i < args.length; i++) {
  const arg = args[i];
  if (arg === "--help") {
    console.log(
      "Usage: bun scripts/lightkurve-parity/validate-fma.ts [CASES.json] [--input CASES.json] [--output REPORT.json]",
    );
    process.exit(0);
  }
  if (arg === "--input" || arg === "--output") {
    const value = args[++i];
    if (!value || value.startsWith("--")) throw new Error(`Missing path for ${arg}`);
    if (arg === "--input") input = resolve(value);
    else output = resolve(value);
  } else if (i === 0 && !arg.startsWith("--")) {
    input = resolve(arg);
  } else {
    throw new Error(`Unknown argument: ${arg}`);
  }
}

const helper = Bun.file(resolve(root, "apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts"));
const helperHash = Bun.CryptoHasher.hash("sha256", await helper.arrayBuffer(), "hex");
const reference: Reference = await Bun.file(input).json();
if (reference.schemaVersion !== 1 || !Array.isArray(reference.cases) || !reference.cases.length) {
  throw new Error("Invalid or empty native FMA reference");
}
const caseHash = Bun.CryptoHasher.hash("sha256", JSON.stringify(reference.cases), "hex");
if (caseHash !== reference.metadata.casesSha256) throw new Error("FMA case checksum mismatch");

const view = new DataView(new ArrayBuffer(8));
const fromBits = (raw: string) => {
  if (!/^[0-9a-f]{16}$/.test(raw)) throw new Error(`Invalid binary64 bits: ${raw}`);
  view.setBigUint64(0, BigInt(`0x${raw}`));
  return view.getFloat64(0);
};
const bits = (value: number) => {
  view.setFloat64(0, value);
  return view.getBigUint64(0).toString(16).padStart(16, "0");
};
const decimal = (value: number): number | string =>
  Number.isNaN(value)
    ? "NaN"
    : value === Infinity
      ? "+Infinity"
      : value === -Infinity
        ? "-Infinity"
        : Object.is(value, -0)
          ? "-0"
          : value;
const counts: Record<string, { cases: number; exact: number; mismatch: number }> = {};
const examples: unknown[] = [];
let mismatches = 0;
for (const [category, aa, bb, cc, expected] of reference.cases) {
  const [a, b, c] = [aa, bb, cc].map(fromBits);
  const actual = fusedMultiplyAdd(a, b, c);
  const equal = expected === "NaN" ? Number.isNaN(actual) : bits(actual) === expected;
  const count = (counts[category] ??= { cases: 0, exact: 0, mismatch: 0 });
  count.cases++;
  count[equal ? "exact" : "mismatch"]++;
  if (equal) continue;
  mismatches++;
  if (examples.length < 30)
    examples.push({
      category,
      a: aa,
      b: bb,
      c: cc,
      expected,
      actual: bits(actual),
      decimal: {
        a: decimal(a),
        b: decimal(b),
        c: decimal(c),
        actual: decimal(actual),
        expected: expected === "NaN" ? "NaN" : decimal(fromBits(expected)),
      },
    });
}
if (helperHash !== Bun.CryptoHasher.hash("sha256", await helper.arrayBuffer(), "hex")) {
  throw new Error("Shared FMA helper changed during validation; rerun the probe");
}
const report = {
  schemaVersion: 1,
  comparison: "Exact binary64 bits, including signed zero; NaN payloads ignored.",
  reference: reference.metadata,
  application: {
    bun: Bun.version,
    platform: process.platform,
    arch: process.arch,
    helperSha256: helperHash,
    validatorSha256: Bun.CryptoHasher.hash(
      "sha256",
      await Bun.file(import.meta.path).arrayBuffer(),
      "hex",
    ),
  },
  total: reference.cases.length,
  exact: reference.cases.length - mismatches,
  mismatches,
  counts,
  examples,
};
await mkdir(dirname(output), { recursive: true });
await Bun.write(output, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify({ output, total: report.total, mismatches, counts }, null, 2));
process.exitCode = mismatches ? 1 : 0;
