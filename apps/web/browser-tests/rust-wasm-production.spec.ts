import { readdir } from "node:fs/promises";
import { expect, test } from "@playwright/test";

test("production folded-flux worker lazily loads emitted WASM and returns its provenance", async ({
  page,
}) => {
  const assets = await readdir(new URL("../dist/assets/", import.meta.url));
  const workerAsset = assets.find((name) => /^folded-flux\.worker-.*\.js$/.test(name));
  expect(workerAsset).toBeDefined();
  const wasmResponses: { status: number; mime: string }[] = [];
  page.on("response", (response) => {
    if (new URL(response.url()).pathname.endsWith(".wasm"))
      wasmResponses.push({ status: response.status(), mime: response.headers()["content-type"] });
  });
  await page.goto("/");
  expect(wasmResponses).toHaveLength(0);
  const output = await page.evaluate(async (asset) => {
    const worker = new Worker(`/assets/${asset}`, { type: "module" });
    try {
      return await new Promise<{
        flux: number[];
        counts: number[];
        members: number[];
        execution: unknown;
      }>((resolve, reject) => {
        const timeout = setTimeout(() => reject(new Error("Production worker timed out")), 15_000);
        worker.onerror = (event) => {
          clearTimeout(timeout);
          reject(new Error(event.message));
        };
        worker.onmessage = ({ data }) => {
          clearTimeout(timeout);
          if (data.error) return reject(new Error(data.error));
          const { binned, execution } = data.result;
          resolve({
            flux: Array.from(binned.flux),
            counts: Array.from(binned.counts),
            members: Array.from(binned.memberSourceIndices),
            execution,
          });
        };
        worker.postMessage({
          input: {
            time: Float64Array.of(0, 1, 1.25, 3.25),
            flux: Float64Array.of(1, 3, 5, 7),
            sourceIndices: Uint32Array.of(5, 8, 10, 12),
          },
          period: 10,
          epoch: 0,
          binMinutes: 1440,
        });
      });
    } finally {
      worker.terminate();
    }
  }, workerAsset!);
  expect(output).toMatchObject({
    flux: [1, 4, NaN, 7],
    counts: [1, 2, 0, 1],
    members: [5, 8, 10, 12],
    execution: expect.arrayContaining([
      expect.objectContaining({
        operation: "lightcurve.bin",
        implementationId: "rust-wasm",
        implementationVersion: "astro-lightcurve/0.2.0;astro-wasm/0.1.0",
      }),
    ]),
  });
  expect(wasmResponses).toEqual([{ status: 200, mime: "application/wasm" }]);
});
