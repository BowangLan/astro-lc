import { describe, expect, test } from "bun:test";
import { pcaLqFactorization } from "../src/lib/correctors/pldcorrector/pld-pca-lq";
import reference from "./fixtures/pca-lq-reference.json";

describe("economic LQ retains native reflector arithmetic", () => {
  for (const fixture of reference.cases)
    test(fixture.id, () => {
      const result = pcaLqFactorization(fixture.input);
      expect(result).not.toBeNull();
      expect(result!.packed).toEqual(fixture.packed);
      expect(result!.tau).toEqual(fixture.tau);
      expect(result!.orthogonal).toEqual(fixture.orthogonal);
    });
  test("returns a fallback marker outside the measured rank and exponent domain", () => {
    expect(pcaLqFactorization([[1, 2]])).toBeNull();
    expect(pcaLqFactorization([[1, 2], [3]])).toBeNull();
    expect(
      pcaLqFactorization([
        [Number.NaN, 1],
        [2, 3],
      ]),
    ).toBeNull();
    expect(
      pcaLqFactorization([
        [2 ** 401, 1],
        [2, 3],
      ]),
    ).toBeNull();
    expect(pcaLqFactorization(Array.from({ length: 26 }, () => Array(26).fill(1)))).toBeNull();
  });
});
