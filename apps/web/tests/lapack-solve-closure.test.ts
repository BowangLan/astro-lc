import { expect, test } from "bun:test";
import {
  solveDenseLinearSystem,
  solveLuFactors,
} from "../src/lib/numerics/lapack/lapack-linear-solve";
import { factorLu } from "../src/lib/numerics/lapack/lapack-lu-factorization";
import reference from "./fixtures/lapack-solve-reference.json";

function inputs(n: number, seed: number, family: string) {
  let state = seed >>> 0;
  const next = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296 - 0.5;
  };
  const matrix = Array.from({ length: n }, (_, row) =>
    Float64Array.from(
      { length: n },
      (_, col) => next() + (family === "diagonal" && row === col ? n : 0),
    ),
  );
  const target = Float64Array.from({ length: n }, next);
  return { matrix, target };
}
for (const family of ["diagonal", "signed"])
  test(`binary64 solves exactly match independent native ${family} matrices`, () => {
    for (const fixture of reference.cases.filter((row) => row.family === family)) {
      const { matrix, target } = inputs(fixture.n, fixture.seed, family);
      const before = Float64Array.from([...matrix.flatMap((row) => [...row]), ...target]);
      expect(Bun.CryptoHasher.hash("sha256", new Uint8Array(before.buffer), "hex")).toBe(
        fixture.inputSha256,
      );
      expect(Array.from(solveDenseLinearSystem(matrix, target))).toEqual(fixture.expected);
      const after = Float64Array.from([...matrix.flatMap((row) => [...row]), ...target]);
      expect(Bun.CryptoHasher.hash("sha256", new Uint8Array(after.buffer), "hex")).toBe(
        fixture.inputSha256,
      );
    }
  });
test("already-factorized solves preserve factor arrays and sequential pivots", () => {
  const fixture = reference.cases.find((row) => row.n === 14 && row.family === "signed")!;
  const { matrix, target } = inputs(fixture.n, fixture.seed, fixture.family),
    factor = factorLu(matrix);
  const original = factor.lu.map((row) => Array.from(row)),
    pivots = Array.from(factor.pivots);
  expect(Array.from(solveLuFactors(factor, target))).toEqual(fixture.expected);
  expect(factor.lu.map((row) => Array.from(row))).toEqual(original);
  expect(Array.from(factor.pivots)).toEqual(pivots);
});
test("linear solve rejects incompatible or singular systems and accepts an empty system", () => {
  expect(() => solveDenseLinearSystem([[1, 2]], [1])).toThrow("square");
  expect(() => solveDenseLinearSystem([[1]], [1, 2])).toThrow("dimensions");
  expect(() =>
    solveDenseLinearSystem(
      [
        [1, 2],
        [2, 4],
      ],
      [1, 2],
    ),
  ).toThrow("Singular");
  expect(Array.from(solveDenseLinearSystem([], []))).toEqual([]);
});
