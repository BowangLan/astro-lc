import { expect, test } from "bun:test";
import {
  compareDebugColumn,
  debugJson,
  numericSummary,
  debugRows,
  debugStages,
  debugStatus,
  compareDebugReference,
  fingerprintDebugFile,
} from "../src/features/studio/model/studio-debug-data";
import type { DebugReading } from "../src/features/studio/model/studio-debug-data";
import { StudioDebugStore } from "../src/features/studio/state/studio-debug-store";
import { StudioStore } from "../src/features/studio/state/studio-store";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import type { FitsObservation } from "../src/features/studio/model/fits";

const observation: FitsObservation = {
  target: "test",
  time: Float64Array.of(0, 1, 2),
  timeLabel: "days",
  timeUnit: "d",
  series: [{ name: "PDCSAP_FLUX", unit: "e-/s", flux: Float64Array.of(10, 11, 12) }],
  quality: null,
  aperture: null,
  pixelFrames: null,
};

test("debug serialization preserves nonfinite values, typed arrays, saved sets/maps, and does not expose array references", () => {
  const source = {
    flux: Float64Array.of(1, NaN, Infinity, -Infinity),
    selected: new Set([1, 2]),
    config: new Map([["key", { value: 3 }]]),
  };
  expect(JSON.parse(JSON.stringify(debugJson(source)))).toEqual({
    flux: [1, "NaN", "Infinity", "-Infinity"],
    selected: [1, 2],
    config: [["key", { value: 3 }]],
  });
  expect(numericSummary(source.flux)).toEqual({
    count: 4,
    finite: 1,
    nonfinite: 3,
    min: 1,
    max: 1,
    median: 1,
  });
  expect(numericSummary(Float64Array.of(4, 2))).toMatchObject({ median: 3 });
  expect(numericSummary([])).toMatchObject({ min: null, max: null, median: null });
});

test("reference comparison detects differing lengths and missingness without NaN false passes", () => {
  expect(compareDebugColumn([1, NaN, Infinity], [1, NaN, Infinity], 0).pass).toBe(true);
  expect(compareDebugColumn([1, NaN], [1, 2], 1).pass).toBe(false);
  expect(compareDebugColumn([NaN], [2], 1).maxAbsoluteError).toBe("Infinity");
  expect(compareDebugColumn([1], [1, 2], 100)).toMatchObject({ pass: false, mismatches: 1 });
  expect(compareDebugColumn([1.000001], [1], 1e-5).pass).toBe(true);
});

test("inspector waits for the current worker result to reach the chart and bounds/copies paginated rows", async () => {
  const store = new StudioStore({
    loadObservation: async () => observation,
    createAnalysisStore: () =>
      new PeriodAnalysisStore(() => ({
        onmessage: null,
        onerror: null,
        postMessage() {},
        terminate() {},
      })),
  });
  const observed = new StudioDebugStore();
  try {
    await store.actions.addDataset(new File([], "source.fits"), null, new AbortController().signal);
    const curve = store.getAnalysisInput(store.getSnapshot().activeId).curve!;
    const analysis: DebugReading["analysis"] = {
      status: "ready",
      result: {
        curve,
        period: Float64Array.of(2),
        power: Float64Array.of(1),
        transitTime: Float64Array.of(0),
        duration: Float64Array.of(0.1),
        bestIndex: 0,
        weighting: "unweighted",
        warnings: [],
      },
    };
    const request = { input: curve, period: 2, epoch: 0, binMinutes: null };
    const folded = { ...curve, period: 2, epoch: 0, originalTime: curve.time };
    observed.recordFold({
      request,
      result: { folded, binned: null, execution: [] },
      pending: false,
      error: null,
    });
    const reading = (): DebugReading => ({
      store,
      analysis,
      observed: observed.getSnapshot(),
      reference: null,
      file: null,
      loadError: null,
    });
    expect(debugStatus(reading()).state).toBe("pending");
    const release = observed.recordChart({
      title: "Folded Flux",
      mode: "scatter",
      width: 500,
      height: 200,
      sourceX: folded.time,
      sourceY: folded.flux,
      x: folded.time,
      y: folded.flux,
      rows: null,
      points: [],
      filters: { x: {}, y: {} },
      xDomain: [0, 2],
      yDomain: [10, 12],
    });
    expect(debugStatus(reading()).state).toBe("ready");
    expect(debugRows(reading(), "folded", 1, 1)).toMatchObject({
      totalRows: 3,
      rows: [{ row: 1, flux: 11, sourceIndices: 1 }],
    });
    expect(() => debugRows(reading(), "folded", 0, 2001)).toThrow();
    expect(() => debugRows(reading(), "binned")).toThrow("unavailable");
    expect(debugRows(reading(), "folded", 100, 1)).toMatchObject({ rows: [] });
    const changed: DebugReading = {
      ...reading(),
      analysis: { ...analysis, result: { ...analysis.result, curve: { ...curve } } },
    };
    expect(debugStatus(changed).state).toBe("pending");
    expect(debugStages(changed).folded).toBeUndefined();
    expect(compareDebugReference(reading())).toMatchObject({ status: "unavailable" });
    expect(
      compareDebugReference({
        ...reading(),
        file: { name: "wrong.fits", size: 0, sha256: "wrong" },
        reference: {
          source: { filename: "reference.fits", sha256: "reference", url: "", tutorial: "" },
          versions: {},
          expected: { inputCount: 3, retainedCount: 3, time: [], flux: [], fluxError: [] },
        },
      }),
    ).toMatchObject({ status: "unavailable", actualSha256: "wrong", expectedSha256: "reference" });
    release();
    expect(debugStatus(reading()).state).toBe("pending");
  } finally {
    store.dispose();
  }
});

test("file identity hashes original FITS bytes identically for compressed and uncompressed uploads", async () => {
  const bytes = new TextEncoder().encode("SIMPLE  = T  test source bytes");
  const compressed = await new Response(
    new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip")),
  ).arrayBuffer();
  const raw = await fingerprintDebugFile(new File([bytes], "data.fits"));
  const gzip = await fingerprintDebugFile(new File([compressed], "data.fits.gz"));
  expect(raw.sha256).toBe(gzip.sha256);
  expect(raw.sha256).toHaveLength(64);
});
