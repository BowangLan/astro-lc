import { expect, test } from "bun:test";
import { fusedMultiplyAdd } from "../src/lib/numerics/ieee754/ieee754-arithmetic";
import normalReference from "./fixtures/ieee754-fma-normal-reference.json";

test("FMA retains a product residual lost by two separately rounded operations", () => {
  const a = 1 + 2 ** -27;
  const b = 1 - 2 ** -27;
  expect(a * b - 1).toBe(0);
  expect(fusedMultiplyAdd(a, b, -1)).toBe(-(2 ** -54));
});

test("FMA handles cancellation across an intermediate overflow", () => {
  expect(fusedMultiplyAdd(Number.MAX_VALUE, 2, -Number.MAX_VALUE)).toBe(Number.MAX_VALUE);
  expect(fusedMultiplyAdd(-Number.MAX_VALUE, 2, Number.MAX_VALUE)).toBe(-Number.MAX_VALUE);
});

test("FMA rounds subnormal halfway values to the even representable result", () => {
  expect(fusedMultiplyAdd(Number.MIN_VALUE, 0.5, Number.MIN_VALUE)).toBe(2 * Number.MIN_VALUE);
  expect(fusedMultiplyAdd(Number.MIN_VALUE, 0.5, 0)).toBe(0);
  expect(Object.is(fusedMultiplyAdd(-Number.MIN_VALUE, 0.5, -0), -0)).toBe(true);
});

test("FMA preserves nonfinite arithmetic and signed zero", () => {
  expect(Number.isNaN(fusedMultiplyAdd(Infinity, 0, 1))).toBe(true);
  expect(fusedMultiplyAdd(Infinity, 2, 1)).toBe(Infinity);
  expect(Object.is(fusedMultiplyAdd(-0, 2, -0), -0)).toBe(true);
});

test("normal-range FMA remains bit-exact at cancellation and half-ULP boundaries", () => {
  const view = new DataView(new ArrayBuffer(8));
  const from = (bits: string) => {
    view.setBigUint64(0, BigInt(`0x${bits}`));
    return view.getFloat64(0);
  };
  for (const fixture of normalReference.cases) {
    const [a, b, c, expected] = fixture.bits.map(from);
    expect(Object.is(fusedMultiplyAdd(a, b, c), expected)).toBe(true);
  }
});
