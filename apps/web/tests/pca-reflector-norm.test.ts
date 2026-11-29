import { expect, test } from "bun:test";
import { pcaReflectorNorm } from "../src/lib/correctors/pldcorrector/pld-pca-qr";
import reference from "./fixtures/pca-reflector-norm-reference.json";

for (const fixture of reference.cases) {
  test(`PCA reflector norm preserves native tail contraction: ${fixture.id}`, () => {
    expect(Object.is(pcaReflectorNorm(Float64Array.from(fixture.values)), fixture.expected)).toBe(
      true,
    );
  });
}

test("PCA reflector norm handles empty and zero vectors", () => {
  expect(pcaReflectorNorm(new Float64Array())).toBe(0);
  expect(pcaReflectorNorm(Float64Array.of(0, 0, 0))).toBe(0);
});
