import { expect, test } from "bun:test";
import {
  pcaSmallBidiagonalSvd,
  type PcaBidiagonalLayout,
} from "../src/lib/correctors/pldcorrector/pld-pca-bidiagonal-svd";
import reference from "./fixtures/pca-bidiagonal-svd-reference.json";

for (const fixture of reference.cases) {
  test(`small bidiagonal SVD exactly matches native U/S/VT: ${fixture.id}`, () => {
    const layout = ("layout" in fixture ? fixture.layout : undefined) as
      | PcaBidiagonalLayout
      | undefined;
    const result = pcaSmallBidiagonalSvd(fixture.d, fixture.e, fixture.uplo as "U" | "L", layout);
    expect(result).not.toBeNull();
    expect(result!.info).toBe(0);
    for (let i = 0; i < fixture.d.length; i++) {
      expect(result!.diagonal[i] === fixture.expected.diagonal[i]).toBe(true);
      for (let j = 0; j < fixture.d.length; j++) {
        expect(result!.left[i][j] === fixture.expected.left[i][j]).toBe(true);
        expect(result!.rightTranspose[i][j] === fixture.expected.rightTranspose[i][j]).toBe(true);
      }
    }
  });
}

test("native layout fixtures reject a canonical-buffer assumption", () => {
  const changed = reference.cases.filter((fixture) => {
    if (!("layout" in fixture)) return false;
    const canonical = pcaSmallBidiagonalSvd(fixture.d, fixture.e, fixture.uplo as "U" | "L")!;
    return canonical.left.some((row, i) =>
      row.some((value, j) => value !== fixture.expected.left[i][j]),
    );
  });
  expect(changed.length).toBeGreaterThan(0);
});

test("small bidiagonal SVD preserves caller-owned arrays", () => {
  const fixture = reference.cases[0];
  const diagonal = Float64Array.from(fixture.d),
    offDiagonal = Float64Array.from(fixture.e);
  pcaSmallBidiagonalSvd(diagonal, offDiagonal, "U");
  expect(Array.from(diagonal)).toEqual(fixture.d);
  expect(Array.from(offDiagonal)).toEqual(fixture.e);
});

test("small bidiagonal SVD reports unsupported inputs for caller fallback", () => {
  expect(pcaSmallBidiagonalSvd(new Float64Array(26), new Float64Array(25))).toBeNull();
  expect(pcaSmallBidiagonalSvd([1, 2], [])).toBeNull();
  expect(pcaSmallBidiagonalSvd([Infinity], [])).toBeNull();
  expect(pcaSmallBidiagonalSvd([2 ** -401], [])).toBeNull();
  expect(pcaSmallBidiagonalSvd([1, 2], [0.2], "U", { leftLeadingDimension: 1 })).toBeNull();
});
