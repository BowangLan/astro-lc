import { describe, expect, test } from "bun:test";
import { AstroEngine } from "../src/lib/astro/engine/astro-engine";
import type {
  AstroImplementation,
  AstroOperationRequests,
  AstroSapResult,
} from "../src/lib/astro/engine/astro-engine-types";
import {
  createTypeScriptAstroEngine,
  createTypeScriptAstroImplementation,
} from "../src/lib/astro/engine/typescript-astro-engine";
import type { FluxInput } from "../src/lib/lightcurve/light-curve-data";
import { flattenLightCurve } from "../src/lib/lightcurve/flatten/flatten-lightcurve";
import { searchPeriods } from "../src/lib/periodogram/period-search/period-search";
import { extractSapLightCurve } from "../src/lib/photometry/sap/sap-photometry";
import reference from "./fixtures/period-search-reference.json";

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function fluxInput(): FluxInput {
  return {
    time: Float64Array.of(0, 1, 2, 3, 4),
    flux: Float64Array.of(1, 2, 3, 2, 1),
    fluxError: new Float64Array(5).fill(0.1),
    sourceIndices: Uint32Array.of(10, 11, 12, 13, 14),
    timeMetadata: { unit: "d", format: "btjd", scale: "tdb", referenceBjd: 2457000 },
    fluxUnit: "e-/s",
  };
}

function flattenImplementation(
  id: string,
  overrides: Partial<AstroImplementation> = {},
): AstroImplementation {
  return {
    id,
    version: "test-1",
    operations: {
      "lightcurve.flatten": ({ input }) => ({
        curve: input,
        trend: new Float64Array(input.time.length),
      }),
    },
    ...overrides,
  };
}

const sapRequest: AstroOperationRequests["photometry.sap"] = {
  input: {
    time: Float64Array.of(0, 1, 2),
    pixelFrames: {
      width: 2,
      height: 2,
      values: Float32Array.of(1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6),
      errors: new Float32Array(12).fill(1),
      cadenceRows: Uint32Array.of(0, 1, 2),
    },
  },
  options: { aperture_mask: "all" },
  sourceIndices: Uint32Array.of(11, 22, 33),
  timeMetadata: { unit: "d", format: "btjd", scale: "tdb" },
  fluxUnit: "e-/s",
};

describe("browser astronomy engine", () => {
  test("selects implementations per method and exposes capabilities without initialization", async () => {
    let initialized = 0;
    const alternate = flattenImplementation("rust-test", {
      initialize: () => {
        initialized++;
      },
    });
    const engine = createTypeScriptAstroEngine([alternate], { "lightcurve.flatten": "rust-test" });
    expect(engine.capabilities()).toHaveLength(11);
    expect(engine.supports("lightcurve.flatten", "rust-test")).toBe(true);
    expect(initialized).toBe(0);
    const alternateResult = await engine.run("lightcurve.flatten", { input: fluxInput() });
    expect(alternateResult.provenance).toEqual({
      operation: "lightcurve.flatten",
      implementationId: "rust-test",
      implementationVersion: "test-1",
    });
    expect(initialized).toBe(1);
    const nativeResult = await engine.run("photometry.sap", sapRequest);
    expect(nativeResult.provenance.implementationId).toBe("typescript");
    const override = await engine.run(
      "lightcurve.flatten",
      { input: fluxInput(), options: { windowLength: 3 } },
      { implementationId: "typescript" },
    );
    expect(override.provenance.implementationId).toBe("typescript");
    await engine.dispose();
  });

  test("rejects unsupported explicit selections instead of falling back", async () => {
    const engine = createTypeScriptAstroEngine([flattenImplementation("rust-test")]);
    expect(engine.supports("photometry.sap", "rust-test")).toBe(false);
    await expect(
      engine.run("photometry.sap", sapRequest, { implementationId: "rust-test" }),
    ).rejects.toThrow("does not support");
    await expect(
      engine.run("photometry.sap", sapRequest, { implementationId: "missing" }),
    ).rejects.toThrow("does not support");
    expect(
      () => new AstroEngine([flattenImplementation("same"), flattenImplementation("same")]),
    ).toThrow("Duplicate");
    expect(
      () => new AstroEngine([flattenImplementation("partial")], { "photometry.sap": "partial" }),
    ).toThrow("does not support");
    await engine.dispose();
  });

  test("initializes once and serializes jobs that share a runtime", async () => {
    const initStarted = deferred();
    const initRelease = deferred();
    const firstStarted = deferred();
    const firstRelease = deferred();
    const calls: string[] = [];
    let initializeCount = 0;
    let running = 0;
    const implementation = flattenImplementation("serialized", {
      initialize: async () => {
        initializeCount++;
        initStarted.resolve();
        await initRelease.promise;
      },
      operations: {
        "lightcurve.flatten": async ({ input }) => {
          expect(running).toBe(0);
          running++;
          calls.push("start");
          if (calls.length === 1) {
            firstStarted.resolve();
            await firstRelease.promise;
          }
          calls.push("finish");
          running--;
          return { curve: input, trend: new Float64Array(input.time.length) };
        },
      },
    });
    const engine = new AstroEngine([implementation]);
    const first = engine.run("lightcurve.flatten", { input: fluxInput() });
    const second = engine.run("lightcurve.flatten", { input: fluxInput() });
    await initStarted.promise;
    expect(initializeCount).toBe(1);
    expect(calls).toEqual([]);
    initRelease.resolve();
    await firstStarted.promise;
    expect(calls).toEqual(["start"]);
    firstRelease.resolve();
    await Promise.all([first, second]);
    expect(initializeCount).toBe(1);
    expect(calls).toEqual(["start", "finish", "start", "finish"]);
    await engine.dispose();
  });

  test("different implementations do not block each other's jobs", async () => {
    const started = deferred();
    const release = deferred();
    const engine = new AstroEngine([
      flattenImplementation("slow", {
        initialize: async () => {
          started.resolve();
          await release.promise;
        },
      }),
      flattenImplementation("fast"),
    ]);
    const first = engine.run(
      "lightcurve.flatten",
      { input: fluxInput() },
      { implementationId: "slow" },
    );
    await started.promise;
    const second = await engine.run(
      "lightcurve.flatten",
      { input: fluxInput() },
      { implementationId: "fast" },
    );
    expect(second.provenance.implementationId).toBe("fast");
    release.resolve();
    await first;
    await engine.dispose();
  });

  test("snapshots borrowed and runtime-owned arrays before allowing transfers or another job", async () => {
    const runtimeFlux = Float32Array.of(1.25, NaN, -0);
    const runtimeCentroid = Float64Array.of(1, 2, 3);
    const output: AstroSapResult = {
      curve: {
        time: sapRequest.input.time,
        flux: runtimeFlux,
        sourceIndices: sapRequest.sourceIndices!,
      },
      centroidCol: runtimeCentroid,
      centroidRow: runtimeCentroid,
      diagnostics: {
        method: "sap",
        reference: "test",
        resolvedMaskKind: "all",
        aperturePixels: [0],
        fluxMethod: "sum",
        centroidMethod: "moments",
        warnings: [],
      },
    };
    const engine = new AstroEngine([
      { id: "memory", version: "1", operations: { "photometry.sap": () => output } },
    ]);
    const first = await engine.run("photometry.sap", sapRequest);
    expect(first.result.curve.flux).toBeInstanceOf(Float32Array);
    for (let i = 0; i < runtimeFlux.length; i++) {
      expect(Object.is(first.result.curve.flux[i], runtimeFlux[i])).toBe(true);
    }
    expect(first.result.curve.time).not.toBe(sapRequest.input.time);
    expect(first.result.centroidCol).toBe(first.result.centroidRow);
    structuredClone(first.result, {
      transfer: [
        first.result.curve.time.buffer,
        first.result.curve.flux.buffer,
        first.result.curve.sourceIndices.buffer,
        first.result.centroidCol.buffer,
      ],
    });
    expect(sapRequest.input.time.length).toBe(3);
    expect(sapRequest.sourceIndices!.length).toBe(3);
    expect(runtimeFlux.length).toBe(3);
    expect(runtimeCentroid.length).toBe(3);
    runtimeFlux[0] = 8;
    const second = await engine.run("photometry.sap", sapRequest);
    expect(second.result.curve.flux[0]).toBe(8);
    await engine.dispose();
  });

  test("preserves original algorithm outputs and explicit units/cadence identities", async () => {
    const engine = createTypeScriptAstroEngine();
    const expected = extractSapLightCurve(sapRequest.input, sapRequest.options);
    const { result } = await engine.run("photometry.sap", sapRequest);
    expect(result.curve.flux).toEqual(expected.flux);
    expect(result.curve.fluxError).toEqual(expected.fluxError);
    expect(result.centroidCol).toEqual(expected.centroidCol);
    expect(result.diagnostics).toEqual(expected.diagnostics);
    expect(result.curve.sourceIndices).toEqual(sapRequest.sourceIndices);
    expect(result.curve.timeMetadata).toEqual(sapRequest.timeMetadata);
    expect(result.curve.fluxUnit).toBe("e-/s");
    await expect(
      engine.run("photometry.sap", { ...sapRequest, sourceIndices: Uint32Array.of(9) }),
    ).rejects.toThrow("matching lengths");
    await engine.dispose();
  });

  test("periodogram methods preserve numerical results and declare power semantics", async () => {
    const input: FluxInput = {
      time: Float64Array.from(reference.time),
      flux: Float64Array.from(reference.flux),
      fluxError: Float64Array.from(reference.fluxError),
      sourceIndices: Uint32Array.from(reference.time, (_, i) => i + 10),
      timeMetadata: { unit: "d" },
      fluxUnit: "e-/s",
    };
    const options = {
      flatten: false,
      windowLength: 101,
      minimumPeriod: reference.minimumPeriod,
      maximumPeriod: reference.maximumPeriod,
      frequencyFactor: reference.frequencyFactor,
      durations: [0.1, 0.2],
    };
    const engine = createTypeScriptAstroEngine();
    for (const method of ["bls", "lomb-scargle"] as const) {
      const actual = await engine.run(
        method === "bls" ? "periodogram.bls" : "periodogram.lomb-scargle",
        { input, options },
      );
      const expected = searchPeriods(input, { ...options, method });
      expect(actual.result.power).toEqual(expected.power);
      expect(actual.result.period).toEqual(expected.period);
      expect(actual.result.curve).toEqual(input);
      expect(actual.result.curve.flux).not.toBe(input.flux);
      expect(actual.result.powerUnit).toBe(method === "bls" ? null : "e-/s");
      expect(actual.result.powerNormalization).toBe(
        method === "bls" ? "box-log-likelihood" : "amplitude",
      );
    }
    await engine.dispose();
  });

  test("flattening and folding carry units and source cadence identity", async () => {
    const input = fluxInput();
    const engine = createTypeScriptAstroEngine();
    const flattened = await engine.run("lightcurve.flatten", {
      input,
      options: { windowLength: 3 },
    });
    expect(flattened.result.curve.flux).toEqual(
      flattenLightCurve(input, { windowLength: 3 }).curve.flux,
    );
    expect(flattened.result.curve.fluxUnit).toBe("relative");
    expect(flattened.result.curve.timeMetadata).toEqual(input.timeMetadata);
    const folded = await engine.run("lightcurve.fold", { input, period: 3, epoch: 1 });
    expect(folded.result.fluxUnit).toBe(input.fluxUnit);
    expect(folded.result.timeMetadata).toEqual({ unit: "d" });
    for (let i = 0; i < folded.result.time.length; i++) {
      const originalIndex = folded.result.sourceIndices[i] - 10;
      expect(folded.result.originalTime[i]).toBe(input.time[originalIndex]);
      expect(folded.result.flux[i]).toBe(input.flux[originalIndex]);
    }
    await engine.dispose();
  });

  test("aborted queued work does not initialize its runtime", async () => {
    let initialized = 0;
    const engine = new AstroEngine([
      flattenImplementation("cancel", {
        initialize: () => {
          initialized++;
        },
      }),
    ]);
    const controller = new AbortController();
    controller.abort();
    await expect(
      engine.run("lightcurve.flatten", { input: fluxInput() }, { signal: controller.signal }),
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(initialized).toBe(0);
    await engine.dispose();
  });

  test("cancellation suppresses a late result without corrupting the runtime queue", async () => {
    const started = deferred();
    const release = deferred();
    let calls = 0;
    const engine = new AstroEngine([
      flattenImplementation("cancel", {
        operations: {
          "lightcurve.flatten": async ({ input }) => {
            calls++;
            if (calls === 1) {
              started.resolve();
              await release.promise;
            }
            return { curve: input, trend: new Float64Array(input.time.length) };
          },
        },
      }),
    ]);
    const controller = new AbortController();
    const late = engine.run(
      "lightcurve.flatten",
      { input: fluxInput() },
      { signal: controller.signal },
    );
    await started.promise;
    controller.abort();
    const rejected = late.catch((error: unknown) => error);
    release.resolve();
    expect(await rejected).toMatchObject({ name: "AbortError" });
    expect(
      (await engine.run("lightcurve.flatten", { input: fluxInput() })).result.curve.flux,
    ).toEqual(fluxInput().flux);
    await engine.dispose();
  });

  test("initialization failure stays explicit, and disposal releases resources once", async () => {
    let initialized = 0;
    let disposed = 0;
    const engine = new AstroEngine([
      flattenImplementation("broken", {
        initialize: () => {
          initialized++;
          throw new Error("WASM failed to load");
        },
        dispose: () => {
          disposed++;
        },
      }),
    ]);
    await expect(engine.run("lightcurve.flatten", { input: fluxInput() })).rejects.toThrow(
      "WASM failed to load",
    );
    await expect(engine.run("lightcurve.flatten", { input: fluxInput() })).rejects.toThrow(
      "WASM failed to load",
    );
    expect(initialized).toBe(1);
    const disposal = engine.dispose();
    expect(engine.dispose()).toBe(disposal);
    await disposal;
    expect(disposed).toBe(1);
    expect(engine.supports("lightcurve.flatten")).toBe(false);
    await expect(engine.run("lightcurve.flatten", { input: fluxInput() })).rejects.toThrow(
      "disposed",
    );
  });

  test("disposal waits for active computation and rejects queued work", async () => {
    const started = deferred();
    const release = deferred();
    let disposed = 0;
    let calls = 0;
    const engine = new AstroEngine([
      flattenImplementation("closing", {
        dispose: () => {
          disposed++;
        },
        operations: {
          "lightcurve.flatten": async ({ input }) => {
            calls++;
            started.resolve();
            await release.promise;
            return { curve: input, trend: new Float64Array(input.time.length) };
          },
        },
      }),
    ]);
    const running = engine.run("lightcurve.flatten", { input: fluxInput() });
    await started.promise;
    const queued = engine.run("lightcurve.flatten", { input: fluxInput() });
    const rejected = queued.catch((error: unknown) => error);
    const disposal = engine.dispose();
    expect(disposed).toBe(0);
    release.resolve();
    await running;
    expect(await rejected).toMatchObject({ message: "The astronomy engine has been disposed." });
    await disposal;
    expect(calls).toBe(1);
    expect(disposed).toBe(1);
  });

  test("all current scientific operations are registered in the TypeScript implementation", () => {
    expect(Object.keys(createTypeScriptAstroImplementation().operations).sort()).toEqual([
      "correctors.cbv",
      "correctors.pld",
      "correctors.sff",
      "lightcurve.bin",
      "lightcurve.flatten",
      "lightcurve.fold",
      "periodogram.bls",
      "periodogram.lomb-scargle",
      "photometry.prf",
      "photometry.sap",
    ]);
  });
});
