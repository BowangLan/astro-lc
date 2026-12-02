import { expect, test } from "bun:test";
import { readFile } from "node:fs/promises";
import * as bindings from "@astro-lc/astro-wasm";
import { createRustWasmAstroImplementation } from "../../../apps/web/src/lib/astro/implementations/rust-wasm/rust-wasm-implementation";
import { createTypeScriptAstroEngine } from "../../../apps/web/src/lib/astro/engine/typescript-astro-engine";
import { binLightCurve } from "../../../apps/web/src/lib/lightcurve/bin/bin-lightcurve";
import type { FluxInput } from "../../../apps/web/src/lib/lightcurve/light-curve-data";

async function load() {
  await bindings.default({
    module_or_path: await readFile(new URL("../generated/astro_wasm_bg.wasm", import.meta.url)),
  });
  return bindings;
}
// Compare IEEE values rather than NaN payload bits in typed-array storage.
function columns(value: object) {
  return Object.fromEntries(
    Object.entries(value).map(([key, item]) => [
      key,
      ArrayBuffer.isView(item) ? Array.from(item as Float64Array) : item,
    ]),
  );
}
function curve(): FluxInput {
  return {
    time: Float64Array.of(0, 1, 1.25, 3.25),
    flux: Float64Array.of(1, 3, NaN, 7),
    fluxError: Float64Array.of(3, 4, NaN, 1),
    sourceIndices: Uint32Array.of(5, 8, 10, 12),
  };
}

test("compiled WASM binning preserves edges, missingness, membership, and engine identity", async () => {
  let loads = 0;
  const engine = createTypeScriptAstroEngine(
    [
      createRustWasmAstroImplementation(async () => {
        loads++;
        return load();
      }),
    ],
    { "lightcurve.bin": "rust-wasm" },
  );
  expect(loads).toBe(0);
  expect(engine.capabilities().some((c) => c.implementationId === "rust-wasm")).toBe(true);
  const cases = [
    curve(),
    { ...curve(), fluxError: undefined },
    { time: new Float64Array(), flux: new Float64Array(), sourceIndices: new Uint32Array() },
    {
      time: Float64Array.of(-1, -1),
      flux: Float64Array.of(2, 4),
      sourceIndices: Uint32Array.of(7, 9),
    },
  ];
  for (const input of cases) {
    const actual = await engine.run("lightcurve.bin", { input, binSize: 1 });
    expect(columns(actual.result)).toEqual(columns(binLightCurve(input, 1)));
    expect(actual.provenance).toMatchObject({
      implementationId: "rust-wasm",
      implementationVersion: bindings.implementation_version(),
    });
  }
  // Independent Lightkurve 2.6.0/Astropy 8.0.3 boundary oracle. Absolute
  // float64 timestamps at fractional edges are not exact translated offsets.
  const edgeInput: FluxInput = {
    time: Float64Array.from([0, 0.5, 1, 2, 3, 4], (i) => -10 + i * 0.1),
    flux: Float64Array.of(0, 1, 2, 3, 4, 5),
    sourceIndices: Uint32Array.of(0, 1, 2, 3, 4, 5),
  };
  const edge = await engine.run("lightcurve.bin", { input: edgeInput, binSize: 0.1 });
  expect([...edge.result.flux]).toEqual([1, 3, NaN, 4, 5]);
  expect([...edge.result.counts]).toEqual([3, 1, 0, 1, 1]);
  expect([...edge.result.memberOffsets]).toEqual([0, 3, 4, 4, 5, 6]);
  const denseInput: FluxInput = {
    time: Float64Array.from({ length: 21 }, (_, i) => -10 + i * 0.1),
    flux: Float64Array.from({ length: 21 }, (_, i) => i),
    sourceIndices: Uint32Array.from({ length: 21 }, (_, i) => i),
  };
  const dense = await engine.run("lightcurve.bin", { input: denseInput, binSize: 0.1 });
  expect([...dense.result.flux]).toEqual([
    0.5,
    2,
    NaN,
    3,
    4.5,
    6,
    7,
    NaN,
    8,
    9.5,
    11,
    12,
    NaN,
    13,
    14.5,
    16,
    17,
    NaN,
    18.5,
    20,
  ]);
  expect(loads).toBe(1);
  for (const binSize of [0, -1, NaN, Infinity, 1e-100])
    await expect(engine.run("lightcurve.bin", { input: curve(), binSize })).rejects.toThrow();
  await expect(
    engine.run("lightcurve.bin", {
      input: { ...curve(), sourceIndices: new Uint32Array() },
      binSize: 1,
    }),
  ).rejects.toThrow("aligned");
  for (const input of [
    { ...curve(), time: Float64Array.of(1, 0, 1.25, 3.25) },
    { ...curve(), time: Float64Array.of(NaN, 1, 1.25, 3.25) },
    { ...curve(), fluxError: new Float64Array() },
  ])
    await expect(engine.run("lightcurve.bin", { input, binSize: 1 })).rejects.toThrow();
  await engine.dispose();
  await expect(engine.run("lightcurve.bin", { input: curve(), binSize: 1 })).rejects.toThrow(
    "disposed",
  );
});

test("WASM outputs survive memory growth, subsequent jobs, and transferred buffers", async () => {
  const module = await bindings.default({
    module_or_path: await readFile(new URL("../generated/astro_wasm_bg.wasm", import.meta.url)),
  });
  const engine = createTypeScriptAstroEngine([createRustWasmAstroImplementation(load)], {
    "lightcurve.bin": "rust-wasm",
  });
  const input = curve();
  const { result } = await engine.run("lightcurve.bin", { input, binSize: 1 });
  module.memory.grow(4);
  expect(columns(result)).toEqual(columns(binLightCurve(input, 1)));
  structuredClone(result, { transfer: [result.flux.buffer] });
  expect(result.flux.byteLength).toBe(0);
  const second = await engine.run("lightcurve.bin", { input, binSize: 1 });
  expect(columns(second.result)).toEqual(columns(binLightCurve(input, 1)));
  expect(input.flux.byteLength).toBe(32);
  const controller = new AbortController();
  const pending = engine.run(
    "lightcurve.bin",
    { input, binSize: 1 },
    { signal: controller.signal },
  );
  controller.abort();
  await expect(pending).rejects.toThrow("cancelled");
  await engine.dispose();
});
