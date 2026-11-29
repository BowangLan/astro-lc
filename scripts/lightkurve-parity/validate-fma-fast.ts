import { resolve } from "node:path";
import { fusedMultiplyAdd } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";

const input = resolve(process.argv[2] ?? ".cache/lightkurve-parity/fma-fast-native.bin");
const output = resolve(process.argv[3] ?? ".cache/lightkurve-parity/fma-fast-validation.json");
const metadata = await Bun.file(input + ".json").json();
const bytes = await Bun.file(input).arrayBuffer();
if (metadata.format !== "float64-le-a-b-c-expected" || bytes.byteLength !== metadata.count * 32) {
  throw new Error("Invalid native FMA binary corpus");
}
if (Bun.CryptoHasher.hash("sha256", bytes, "hex") !== metadata.sha256)
  throw new Error("Native corpus hash mismatch");
const helper = Bun.file(
  new URL("../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic.ts", import.meta.url),
);
const helperSha256 = Bun.CryptoHasher.hash("sha256", await helper.arrayBuffer(), "hex");
const view = new DataView(bytes);
const failures = [];
let mismatches = 0;
const start = performance.now();
for (let index = 0; index < metadata.count; index++) {
  const offset = index * 32;
  const a = view.getFloat64(offset, true),
    b = view.getFloat64(offset + 8, true),
    c = view.getFloat64(offset + 16, true);
  const expected = view.getFloat64(offset + 24, true);
  const actual = fusedMultiplyAdd(a, b, c);
  if (Object.is(actual, expected) || (Number.isNaN(actual) && Number.isNaN(expected))) continue;
  mismatches++;
  if (failures.length < 10) failures.push({ index, a, b, c, expected, actual });
}
if (helperSha256 !== Bun.CryptoHasher.hash("sha256", await helper.arrayBuffer(), "hex"))
  throw new Error("FMA source changed during validation");
const report = {
  schemaVersion: 1,
  comparison: "Exact binary64 including signed zero; NaN payloads ignored.",
  reference: metadata,
  application: {
    helperSha256,
    bun: Bun.version,
    platform: process.platform,
    arch: process.arch,
    validatorSha256: Bun.CryptoHasher.hash(
      "sha256",
      await Bun.file(import.meta.path).arrayBuffer(),
      "hex",
    ),
  },
  count: metadata.count,
  exact: metadata.count - mismatches,
  mismatches,
  elapsedMilliseconds: performance.now() - start,
  failures,
};
await Bun.write(output, JSON.stringify(report, null, 2) + "\n");
console.log(
  JSON.stringify({
    count: report.count,
    mismatches,
    elapsedMilliseconds: report.elapsedMilliseconds,
  }),
);
process.exitCode = mismatches ? 1 : 0;
