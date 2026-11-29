import { expect, test } from "bun:test";
import reference from "./fixtures/centroid-closure-reference.json";
import { centroidQuadratic } from "../src/lib/photometry/sap/sap-centroids";

for (const group of [
  "float64-signed",
  "float32-positive",
  "float64-near-flat",
  "float32-masked",
  "float64-masked",
]) {
  test(`quadratic coordinates exactly match native GEMV rounding: ${group}`, () => {
    for (const fixture of reference.cases.filter((row) => row.name.startsWith(group))) {
      const Storage = fixture.storage === "float32" ? Float32Array : Float64Array;
      const actual = centroidQuadratic(Storage.from(fixture.values), 3, 3, fixture.mask);
      for (let i = 0; i < 2; i++) {
        const expected = fixture.expected[i] === "NaN" ? NaN : fixture.expected[i];
        expect(actual[i] === expected || (Number.isNaN(actual[i]) && Number.isNaN(expected))).toBe(
          true,
        );
      }
    }
  });
}
