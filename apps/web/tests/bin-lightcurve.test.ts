import { expect, test } from "bun:test";
import { binLightCurve } from "../src/lib/lightcurve/bin/bin-lightcurve";
import { selectLightCurve } from "../src/lib/lightcurve/selection/select-lightcurve";
import type { FluxInput } from "../src/lib/lightcurve/light-curve-data";

function curve(): FluxInput {
  return {
    time: Float64Array.of(0, 1, 1.25, 3.25),
    flux: Float64Array.of(1, 3, 5, 7),
    fluxError: Float64Array.of(3, 4, 2, 1),
    sourceIndices: Uint32Array.of(5, 8, 10, 12),
  };
}

test("equal-duration bins use right-closed edges, midpoint times, means, RMS errors, and many-to-one lineage", () => {
  const input = curve();
  const b = binLightCurve(input, 1);
  expect([...b.time]).toEqual([0.5, 1.5, 2.5, 3.5]);
  expect([...b.flux]).toEqual([2, 5, NaN, 7]);
  expect([...b.fluxError]).toEqual([Math.sqrt(12.5), 2, NaN, 1]);
  expect([...b.counts]).toEqual([2, 1, 0, 1]);
  expect([...b.memberOffsets]).toEqual([0, 2, 3, 3, 4]);
  expect([...b.memberSourceIndices]).toEqual([5, 8, 10, 12]);
  expect(b.memberSourceIndices).not.toBe(input.sourceIndices);
  expect([...input.flux]).toEqual([1, 3, 5, 7]);
});

test("missing uncertainties use population scatter; missing flux and errors retain bins and lineage", () => {
  const input = curve();
  input.fluxError = undefined;
  expect([...binLightCurve(input, 1).fluxError]).toEqual([1, 0, NaN, 0]);
  input.flux[0] = NaN;
  input.fluxError = Float64Array.of(NaN, 4, NaN, 1);
  const b = binLightCurve(input, 1);
  expect([...b.flux]).toEqual([3, 5, NaN, 7]);
  expect([...b.fluxError]).toEqual([4, NaN, NaN, 1]);
  expect([...b.counts]).toEqual([2, 1, 0, 1]);
});

test("bin validation rejects invalid sizes and mismatched or unsorted columns", () => {
  for (const size of [0, -1, NaN, Infinity, 1e-10])
    expect(() => binLightCurve(curve(), size)).toThrow();
  expect(() => binLightCurve({ ...curve(), time: Float64Array.of(1, 0, 2, 3) }, 1)).toThrow(
    "sorted",
  );
  expect(() => binLightCurve({ ...curve(), flux: Float64Array.of(1) }, 1)).toThrow("aligned");
  const empty: FluxInput = {
    time: new Float64Array(),
    flux: new Float64Array(),
    sourceIndices: new Uint32Array(),
  };
  expect(binLightCurve(empty, 1).time.length).toBe(0);
});

test("post-flatten selection masks time before sigma clipping and retains cadence identities", () => {
  const input: FluxInput = {
    time: Float64Array.from({ length: 101 }, (_, i) => i),
    flux: new Float64Array(101).fill(1),
    sourceIndices: Uint32Array.from({ length: 101 }, (_, i) => 1000 + i),
  };
  input.flux[10] = 1000;
  input.flux[20] = 10;
  const selected = selectLightCurve(input, [[10, 10]], 6);
  expect(selected.time.length).toBe(99);
  expect([...selected.sourceIndices]).not.toContain(1010);
  expect([...selected.sourceIndices]).not.toContain(1020);
  expect(input.flux[20]).toBe(10);
  expect(() => selectLightCurve(input, [[5, 2]])).toThrow();
});
