import { expect, test } from "bun:test";
import { createTypeScriptAstroEngine } from "../src/lib/astro/engine/typescript-astro-engine";
import type { FluxInput } from "../src/lib/lightcurve/light-curve-data";
import { searchPeriods } from "../src/lib/periodogram/period-search/period-search";
import type {
  PeriodSearchOptions,
  PeriodSearchResult,
} from "../src/lib/periodogram/period-search/period-search-types";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import { computePeriodAnalysis } from "../src/features/studio/computation/period-computation";
import type { PeriodAnalysisWorker } from "../src/features/studio/state/period-analysis-store";
import type {
  PeriodAnalysisRequest,
  PeriodAnalysisResponse,
} from "../src/features/studio/workers/period-analysis-protocol";

const options: PeriodSearchOptions = {
  method: "lomb-scargle",
  flatten: false,
  windowLength: 101,
  minimumPeriod: 0.5,
  maximumPeriod: 5,
  frequencyFactor: 1,
  durations: [0.1],
};

function input(): FluxInput {
  const time = Float64Array.from({ length: 100 }, (_, i) => i * 0.1);
  return {
    time,
    flux: Float64Array.from(time, (t) => 1 + 0.01 * Math.sin((2 * Math.PI * t) / 2.1)),
    fluxError: new Float64Array(time.length).fill(0.001),
    sourceIndices: Uint32Array.from(time, (_, i) => i + 20),
  };
}

function result(curve: FluxInput): PeriodSearchResult {
  return {
    curve,
    period: Float64Array.of(1, 2),
    power: Float64Array.of(0.1, 0.9),
    transitTime: Float64Array.of(0, 0),
    duration: Float64Array.of(0, 0),
    bestIndex: 1,
    weighting: "weighted",
    warnings: [],
  };
}

function fakeRuntime() {
  const workers: {
    worker: PeriodAnalysisWorker;
    posted: PeriodAnalysisRequest[];
    terminated: boolean;
  }[] = [];
  const store = new PeriodAnalysisStore(() => {
    const fake = {
      worker: {} as PeriodAnalysisWorker,
      posted: [] as PeriodAnalysisRequest[],
      terminated: false,
    };
    fake.worker = {
      onmessage: null,
      onerror: null,
      onmessageerror: null,
      postMessage: (request) => fake.posted.push(request),
      terminate: () => {
        fake.terminated = true;
      },
    };
    workers.push(fake);
    return fake.worker;
  });
  function respond(index: number, response: PeriodAnalysisResponse) {
    workers[index].worker.onmessage!({ data: response } as MessageEvent<PeriodAnalysisResponse>);
  }
  return { store, workers, respond };
}

test("completed period jobs reuse their worker and ignore duplicate or older responses", () => {
  const { store, workers, respond } = fakeRuntime();
  const first = input();
  const firstResult = result(first);
  store.request(first, options);
  const firstId = workers[0].posted[0].id;
  const provenance = {
    operation: "periodogram.lomb-scargle" as const,
    implementationId: "fixture",
    implementationVersion: "1",
  };
  const preprocessing = [
    {
      ...provenance,
      operation: "lightcurve.flatten" as const,
      implementationId: "flatten-fixture",
    },
  ];
  respond(0, { id: firstId, result: firstResult, provenance, preprocessing });
  expect(workers[0].terminated).toBe(false);
  expect(store.getSnapshot()).toEqual({
    status: "ready",
    result: firstResult,
    provenance,
    preprocessing,
  });
  expect(store.request(first, options)).toBe(false);
  respond(0, { id: firstId, error: "duplicate response" });
  expect(store.getSnapshot().status).toBe("ready");

  const second = input();
  store.request(second, options);
  expect(workers).toHaveLength(1);
  expect(workers[0].posted).toHaveLength(2);
  respond(0, { id: firstId, error: "old request on reused runtime" });
  expect(store.getSnapshot().status).toBe("pending");
  const secondResult = result(second);
  respond(0, { id: workers[0].posted[1].id, result: secondResult });
  expect(store.getSnapshot().status).toBe("ready");
  expect(workers[0].terminated).toBe(false);
  store.close();
  expect(workers[0].terminated).toBe(true);
});

test("superseding a busy period runtime terminates it and rejects its late callbacks", () => {
  const { store, workers, respond } = fakeRuntime();
  store.request(input(), options);
  const oldError = workers[0].worker.onerror!;
  store.request(input(), options);
  expect(workers).toHaveLength(2);
  expect(workers[0].terminated).toBe(true);
  respond(0, { id: workers[0].posted[0].id, error: "old result" });
  oldError({} as ErrorEvent);
  expect(store.getSnapshot().status).toBe("pending");
  expect(workers[1].terminated).toBe(false);
  store.close();
});

test("period computation failures and runtime crashes allow retrying the same request", () => {
  const { store, workers, respond } = fakeRuntime();
  const curve = input();
  store.request(curve, options);
  respond(0, { id: workers[0].posted[0].id, error: "calculation rejected" });
  expect(workers[0].terminated).toBe(true);
  expect(store.matches(curve, options)).toBe(true);
  expect(store.request(curve, options)).toBe(true);
  expect(workers).toHaveLength(2);
  workers[1].worker.onerror!({} as ErrorEvent);
  expect(store.getSnapshot().status).toBe("error");
  expect(workers[1].terminated).toBe(true);
  expect(store.request(curve, options)).toBe(true);
  workers[2].worker.onmessageerror!({} as MessageEvent);
  expect(store.getSnapshot()).toEqual({
    status: "error",
    message: "The browser could not read the period search response.",
  });
  expect(workers[2].terminated).toBe(true);
  expect(store.request(curve, options)).toBe(true);
  store.close();
});

test("clearing input releases a warm period runtime and closing rejects late results", () => {
  const { store, workers, respond } = fakeRuntime();
  const curve = input();
  store.request(curve, options);
  respond(0, { id: workers[0].posted[0].id, result: result(curve) });
  store.request(null, options);
  expect(workers[0].terminated).toBe(true);
  expect(store.getSnapshot()).toEqual({ status: "idle" });
  store.request(curve, options);
  const id = workers[1].posted[0].id;
  store.close();
  respond(1, { id, result: result(curve) });
  expect(store.getSnapshot()).toEqual({ status: "idle" });
  expect(store.request(curve, options)).toBe(true);
  expect(workers).toHaveLength(3);
  store.close();
});

test("a crashed idle period runtime preserves its result and is replaced for the next job", () => {
  const { store, workers, respond } = fakeRuntime();
  const curve = input();
  const completed = result(curve);
  store.request(curve, options);
  respond(0, { id: workers[0].posted[0].id, result: completed });
  workers[0].worker.onerror!({} as ErrorEvent);
  expect(workers[0].terminated).toBe(true);
  const snapshot = store.getSnapshot();
  expect(snapshot.status).toBe("ready");
  if (snapshot.status === "ready") expect(snapshot.result).toBe(completed);
  store.request(input(), options);
  expect(workers).toHaveLength(2);
  store.close();
});

test("failure to post a period job does not prevent an identical retry", () => {
  let shouldFail = true;
  let terminated = 0;
  const store = new PeriodAnalysisStore(() => ({
    onmessage: null,
    onerror: null,
    postMessage() {
      if (shouldFail) throw new Error("could not post");
    },
    terminate() {
      terminated++;
    },
  }));
  const curve = input();
  store.request(curve, options);
  expect(store.getSnapshot()).toEqual({ status: "error", message: "could not post" });
  expect(terminated).toBe(1);
  shouldFail = false;
  expect(store.request(curve, options)).toBe(true);
  expect(store.getSnapshot().status).toBe("pending");
  store.close();
});

test("a pending subscriber can supersede or close a request before obsolete work is posted", () => {
  const { store, workers, respond } = fakeRuntime();
  const first = input();
  const second = input();
  let supersede = true;
  const unsubscribe = store.subscribe(() => {
    if (store.getSnapshot().status !== "pending" || !supersede) return;
    supersede = false;
    store.request(second, options);
  });
  store.request(first, options);
  expect(workers).toHaveLength(1);
  expect(workers[0].posted).toHaveLength(1);
  expect(workers[0].posted[0].input).toBe(second);
  expect(store.matches(second, options)).toBe(true);
  unsubscribe();
  respond(0, { id: workers[0].posted[0].id, result: result(second) });
  const cancel = store.subscribe(() => {
    if (store.getSnapshot().status === "pending") store.close();
  });
  store.request(first, options);
  expect(workers[0].posted).toHaveLength(1);
  expect(workers[0].terminated).toBe(true);
  expect(store.getSnapshot().status).toBe("idle");
  cancel();
});

test("nested publication deferrals expose only the final request and release once", () => {
  const { store, workers } = fakeRuntime();
  const first = input();
  const second = input();
  let notifications = 0;
  const unsubscribe = store.subscribe(() => {
    notifications++;
    expect(store.matches(second, options)).toBe(true);
  });
  const outer = store.deferNotifications();
  const inner = store.deferNotifications();
  store.request(first, options);
  store.request(second, options);
  inner();
  inner();
  expect(notifications).toBe(0);
  expect(workers[0].terminated).toBe(true);
  outer();
  outer();
  expect(notifications).toBe(1);
  expect(store.getSnapshot().status).toBe("pending");
  unsubscribe();
  store.close();
});

test("period preprocessing uses the selected flatten implementation and records its provenance", async () => {
  let flattenCalls = 0;
  const curve = input();
  const prepared: FluxInput = {
    ...curve,
    flux: Float64Array.from(curve.flux, (value, i) => value + (i % 2) * 0.002),
    fluxUnit: "relative",
  };
  const engine = createTypeScriptAstroEngine(
    [
      {
        id: "flatten-fixture",
        version: "test-1",
        operations: {
          "lightcurve.flatten": () => {
            flattenCalls++;
            return { curve: prepared, trend: new Float64Array(curve.time.length).fill(1) };
          },
        },
      },
    ],
    { "lightcurve.flatten": "flatten-fixture" },
  );
  try {
    const computed = await computePeriodAnalysis(engine, curve, { ...options, flatten: true });
    const expected = searchPeriods(prepared, options);
    expect(flattenCalls).toBe(1);
    expect(computed.result.power).toEqual(expected.power);
    expect(computed.result.curve.flux).toEqual(prepared.flux);
    expect(computed.provenance.operation).toBe("periodogram.lomb-scargle");
    expect(computed.preprocessing).toEqual([
      {
        operation: "lightcurve.flatten",
        implementationId: "flatten-fixture",
        implementationVersion: "test-1",
      },
    ]);

    const constant = { ...curve, flux: new Float64Array(curve.time.length).fill(1) };
    await expect(
      computePeriodAnalysis(engine, constant, { ...options, flatten: true }),
    ).rejects.toThrow("This flux layer is constant; there is no periodic signal to search.");
    expect(flattenCalls).toBe(1);
  } finally {
    await engine.dispose();
  }
});

test("the actual period worker reuses its engine across jobs and recovers a rejected calculation", async () => {
  const worker = new Worker(
    new URL("../src/features/studio/workers/period-analysis.worker.ts", import.meta.url),
  );
  async function run(request: PeriodAnalysisRequest) {
    return new Promise<PeriodAnalysisResponse>((resolve, reject) => {
      worker.onmessage = ({ data }) => resolve(data);
      worker.onerror = (event) => reject(new Error(event.message));
      worker.postMessage(request);
    });
  }
  try {
    const curve = input();
    const expected = searchPeriods(curve, options);
    const response = await run({ id: 1, input: curve, options });
    if ("error" in response) throw new Error(response.error);
    expect(response.id).toBe(1);
    expect(response.provenance?.operation).toBe("periodogram.lomb-scargle");
    expect(response.provenance?.implementationId).toBeTruthy();
    expect(response.preprocessing).toEqual([]);
    expect(response.result.period).toEqual(expected.period);
    expect(response.result.power).toEqual(expected.power);
    expect(response.result.curve.sourceIndices).toEqual(curve.sourceIndices);

    const invalid = { ...curve, flux: new Float64Array(curve.time.length).fill(1) };
    const rejected = await run({ id: 2, input: invalid, options });
    expect("error" in rejected).toBe(true);

    const again = await run({ id: 3, input: curve, options });
    if ("error" in again) throw new Error(again.error);
    expect(again.result.power).toEqual(expected.power);
    expect(again.result.curve.flux).toEqual(curve.flux);
    expect(curve.flux.byteLength).toBe(100 * Float64Array.BYTES_PER_ELEMENT);

    const flattenOptions = { ...options, flatten: true, windowLength: 31 };
    const expectedFlattened = searchPeriods(curve, flattenOptions);
    const flattened = await run({ id: 4, input: curve, options: flattenOptions });
    if ("error" in flattened) throw new Error(flattened.error);
    expect(flattened.preprocessing).toEqual([
      {
        operation: "lightcurve.flatten",
        implementationId: flattened.provenance!.implementationId,
        implementationVersion: flattened.provenance!.implementationVersion,
      },
    ]);
    expect(flattened.result.period).toEqual(expectedFlattened.period);
    expect(flattened.result.power).toEqual(expectedFlattened.power);
    expect(flattened.result.curve.flux).toEqual(expectedFlattened.curve.flux);
    expect(flattened.result.curve.fluxError).toEqual(expectedFlattened.curve.fluxError);
    expect(flattened.result.curve.sourceIndices).toEqual(curve.sourceIndices);

    const constantFlattened = await run({ id: 5, input: invalid, options: flattenOptions });
    expect(constantFlattened).toEqual({
      id: 5,
      error: "This flux layer is constant; there is no periodic signal to search.",
    });
    const captured = await run({
      id: 6,
      input: curve,
      options: { ...flattenOptions, excludeTimeRanges: [[0.2, 0.4]] },
      captureStages: true,
    });
    if ("error" in captured) throw new Error(captured.error);
    expect(captured.trace?.input.flux).toEqual(curve.flux);
    expect(captured.trace?.flattened.flux).toEqual(expectedFlattened.curve.flux);
    expect(captured.trace?.masked.time.every((time) => time < 0.2 || time > 0.4)).toBe(true);
    expect(captured.trace?.clipped.flux).toEqual(captured.result.curve.flux);
    const withoutTrace = await run({ id: 7, input: curve, options });
    expect("trace" in withoutTrace).toBe(false);
  } finally {
    worker.terminate();
  }
}, 10000);
