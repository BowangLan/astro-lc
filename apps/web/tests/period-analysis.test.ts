import { expect, test } from "bun:test";
import { foldLightCurve } from "../src/lib/lightcurve/fold/fold-lightcurve";
import { periodGrid, searchPeriods } from "../src/lib/periodogram/period-search/period-search";
import type { FluxInput } from "../src/lib/lightcurve/light-curve-data";
import type { PeriodSearchOptions } from "../src/lib/periodogram/period-search/period-search-types";
import {
  analysisFluxInput,
  defaultPeriodAnalysis,
  effectivePeriodIndex,
  parseCustomPeriod,
} from "../src/features/studio/model/period-analysis";

import type { FitsObservation } from "../src/features/studio/model/fits";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import type { PeriodAnalysisWorker } from "../src/features/studio/state/period-analysis-store";
import type { PeriodAnalysisRequest } from "../src/features/studio/workers/period-analysis-protocol";
import { StudioStore, selectActiveDataset } from "../src/features/studio/state/studio-store";
import reference from "./fixtures/period-search-reference.json";
import {
  analysisPointIndexForKey,
  nearestAnalysisPoint,
} from "../src/features/studio/model/analysis-chart-selection";
import { processLayerFlux } from "../src/features/studio/model/layer-snapshot";
import { LayerSnapshotCache } from "../src/features/studio/state/layer-snapshot-cache";
import {
  defaultLayerConfig,
  layerConfigCacheKey,
} from "../src/features/studio/model/light-curve-layer";
import {
  parsePeriodogramSettings,
  periodogramSettingsDraft,
} from "../src/features/studio/model/periodogram-settings";

function curve(time: number[], flux: number[], errors?: number[]): FluxInput {
  return {
    time: Float64Array.from(time),
    flux: Float64Array.from(flux),
    fluxError: errors ? Float64Array.from(errors) : undefined,
    sourceIndices: Uint32Array.from(time, (_, i) => i + 10),
  };
}
const blsOptions: PeriodSearchOptions = {
  ...defaultPeriodAnalysis.search,
  flatten: false,
  minimumPeriod: 0.5,
  maximumPeriod: 8,
  durations: [0.1, 0.2],
  frequencyFactor: 10,
};

test("equal-weight amplitude Lomb–Scargle agrees with native Lightkurve fast LS for gapped timestamps", () => {
  const input = curve(reference.time, reference.flux, reference.fluxError);
  const options: PeriodSearchOptions = {
    ...blsOptions,
    method: "lomb-scargle",
    minimumPeriod: reference.minimumPeriod,
    maximumPeriod: reference.maximumPeriod,
    frequencyFactor: reference.frequencyFactor,
  };
  const result = searchPeriods(input, options);
  expect(result.weighting).toBe("unweighted");
  expect(result.period.length).toBe(reference.period.length);
  for (let i = 0; i < result.power.length; i++) {
    expect(Math.abs(result.period[i] - reference.period[i])).toBeLessThan(1e-12);
  }
  // Lightkurve 2.6.0 / Astropy 8.0.3, to_periodogram(period=reference.period[::-1],
  // normalization="amplitude", ls_method="fast"), canonicalized to ascending period.
  // These ordinary regression tolerances do not change the benchmark's exact comparator.
  const expected = [
    [0, 0.0003726723338941503],
    [1, 0.0004410004411513108],
    [13, 0.000352585946137991],
    [77, 0.00159687920698295],
    [111, 0.0017668236812616205],
    [150, 0.003956722979855293],
    [157, 0.0018586185713768634],
  ];
  for (const [index, amplitude] of expected)
    expect(Math.abs(result.power[index] - amplitude)).toBeLessThan(1e-12);
  expect(result.period[result.bestIndex]).toBeCloseTo(2.7, 1);
});

test("BLS recovers repeated transits and a candidate-specific transit epoch without mutating input", () => {
  const times = Array.from({ length: 1501 }, (_, i) => i * 0.02 + 0.001 * Math.sin(i));
  const flux = times.map(
    (time, i) =>
      1 -
      (Math.abs(((((time - 0.7 + 1.5) % 3) + 3) % 3) - 1.5) < 0.1 ? 0.02 : 0) +
      0.0002 * Math.sin(i * 2.1),
  );
  const input = curve(
    times,
    flux,
    times.map(() => 0.001),
  );
  const before = input.flux.slice();
  const result = searchPeriods(input, blsOptions);
  const period = result.period[result.bestIndex];
  expect(Math.abs(period - 3)).toBeLessThan(0.025);
  expect(result.power[result.bestIndex]).toBeGreaterThan(1);
  const epochPhase =
    ((((result.transitTime[result.bestIndex] - 0.7 + period / 2) % period) + period) % period) -
    period / 2;
  expect(Math.abs(epochPhase)).toBeLessThan(0.03);
  expect(input.flux).toEqual(before);
  const folded = foldLightCurve(result.curve, period, result.transitTime[result.bestIndex]);
  const transitPoints = Array.from(folded.flux).flatMap((value, i) =>
    value < 0.985 ? [Math.abs(folded.time[i])] : [],
  );
  expect(Math.max(...transitPoints)).toBeLessThan(0.2);
});

test("period grids are finite and uniform in frequency; impossible or oversized searches fail explicitly", () => {
  const input = curve([0, 0.1, 0.2, 0.3, 30], [1, 0.99, 1, 1, 1]);
  const grid = periodGrid(input, blsOptions);
  const df = (10 * 0.1) / 30 ** 2;
  expect(1 / grid[0] - 1 / grid[1]).toBeCloseTo(df, 12);
  expect(1 / grid[1] - 1 / grid[2]).toBeCloseTo(df, 12);
  expect(() => periodGrid(input, { ...blsOptions, frequencyFactor: 0.00001 })).toThrow("too large");
  expect(() => periodGrid(input, { ...blsOptions, minimumPeriod: 10, maximumPeriod: 1 })).toThrow(
    "Maximum period",
  );
  expect(() => searchPeriods(curve([0, 1, 2, 3, 4], [1, 1, 1, 1, 1]), blsOptions)).toThrow(
    "constant",
  );
  expect(() => searchPeriods(curve([0, 1, 2, 3, 4], [1, NaN, 1, 1, 1]), blsOptions)).toThrow(
    "finite",
  );
});

test("Lomb–Scargle uses equal weights for valid, invalid, and absent uncertainties", () => {
  const input = curve(
    reference.time,
    reference.flux,
    reference.time.map(() => NaN),
  );
  const result = searchPeriods(input, {
    ...blsOptions,
    method: "lomb-scargle",
    frequencyFactor: 1,
  });
  const noErrors = searchPeriods(
    { ...input, fluxError: undefined },
    { ...blsOptions, method: "lomb-scargle", frequencyFactor: 1 },
  );
  const validErrors = searchPeriods(
    { ...input, fluxError: Float64Array.from(reference.fluxError) },
    { ...blsOptions, method: "lomb-scargle", frequencyFactor: 1 },
  );
  expect(result.weighting).toBe("unweighted");
  expect(result.power).toEqual(noErrors.power);
  expect(validErrors.power).toEqual(noErrors.power);
  expect(result.warnings.join(" ")).toContain("equal weights");
});

test("default flattening cannot turn a constant source into a rounding-noise period peak", () => {
  const input = curve(
    Array.from({ length: 300 }, (_, i) => i * 0.02),
    new Array(300).fill(10),
  );
  for (const method of ["bls", "lomb-scargle"] as const) {
    expect(() => searchPeriods(input, { ...blsOptions, method, flatten: true })).toThrow(
      "constant",
    );
  }
});

test("fold preserves all aligned columns and original cadence identities through negative phases", () => {
  const input = curve(
    [1, 2, 3, 4, 5, 6],
    [0.98, 1, 1, 0.98, 1, 1],
    [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
  );
  const folded = foldLightCurve(input, 3, 1);
  expect([...folded.time]).toEqual([-1, -1, 0, 0, 1, 1]);
  expect([...folded.originalTime]).toEqual([3, 6, 1, 4, 2, 5]);
  expect([...folded.sourceIndices]).toEqual([12, 15, 10, 13, 11, 14]);
  expect([...folded.fluxError!]).toEqual([0.03, 0.06, 0.01, 0.04, 0.02, 0.05]);
  expect([...input.time]).toEqual([1, 2, 3, 4, 5, 6]);
  expect(() => foldLightCurve(input, 0)).toThrow("positive");
});

function observation(): FitsObservation {
  return {
    target: "Example",
    time: Float64Array.from([0, 3600, 7200, 10800, 14400]),
    timeLabel: "TIME (s)",
    timeUnit: "s",
    series: [],
    quality: null,
    aperture: null,
    pixelFrames: null,
  };
}

test("feature adapter converts recognized time units and preserves source indices after filtering", () => {
  const obs = observation();
  const raw = { flux: Float64Array.from([1, 2, NaN, 3, 4]) };
  const native = processLayerFlux(
    { ...obs, quality: { name: "QUALITY", flags: Float64Array.from([0, 1, 0, 0, 0]) } },
    raw,
    true,
    false,
  ).processed.curve;
  const input = analysisFluxInput(native, obs);
  expect(input.time[1]).toBeCloseTo(3 / 24, 12);
  expect(obs.time[1]).toBe(3600);
  expect(() => analysisFluxInput(native, { ...obs, timeUnit: "unknown" })).toThrow("recognized");
  expect([...input.sourceIndices]).toEqual([0, 3, 4]);
  expect([...input.flux]).toEqual([1, 3, 4]);
});

test("analysis worker store deduplicates jobs, cancels obsolete jobs and ignores stale results", () => {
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
      postMessage: (message) => fake.posted.push(message),
      terminate: () => {
        fake.terminated = true;
      },
    };
    workers.push(fake);
    return fake.worker;
  });
  const first = curve([0, 1, 2, 3, 4], [1, 2, 1, 2, 1]);
  expect(store.request(first, blsOptions)).toBe(true);
  expect(store.request(first, blsOptions)).toBe(false);
  const stale = workers[0].worker.onmessage;
  store.request({ ...first, flux: first.flux.slice() }, blsOptions);
  expect(workers[0].terminated).toBe(true);
  stale!({ data: { id: workers[0].posted[0].id, error: "stale" } } as MessageEvent);
  expect(store.getSnapshot().status).toBe("pending");
  workers[1].worker.onmessage!({
    data: { id: workers[1].posted[0].id, error: "current" },
  } as MessageEvent);
  expect(store.getSnapshot()).toEqual({ status: "error", message: "current" });
  store.close();
});

test("analysis processing settings reset manual period selection, scoped per dataset", async () => {
  const store = new StudioStore({ loadObservation: async () => null });
  await store.actions.addDataset(new File([], "a.fits"), null, new AbortController().signal);
  store.actions.configureAnalysis({ selectedIndex: 20 });
  expect(selectActiveDataset(store.getSnapshot())!.analysis!.selectedIndex).toBe(20);
  store.actions.configureAnalysis({ periodogramMode: "scatter" });
  expect(selectActiveDataset(store.getSnapshot())!.analysis!.selectedIndex).toBe(20);
  store.actions.configureAnalysis({ hideFlagged: true });
  expect(selectActiveDataset(store.getSnapshot())!.analysis!.selectedIndex).toBeNull();
  await store.actions.addDataset(new File([], "b.fits"), null, new AbortController().signal);
  expect(selectActiveDataset(store.getSnapshot())!.analysis).toBeUndefined();
  store.actions.activateDataset(0);
  expect(selectActiveDataset(store.getSnapshot())!.analysis!.hideFlagged).toBe(true);
  expect(effectivePeriodIndex(999, 3, 5)).toBe(3);
  expect(effectivePeriodIndex(null, 3, 5)).toBe(3);
  expect(effectivePeriodIndex(2, 3, 5)).toBe(2);
  store.dispose();
});

test("folded picking distinguishes repeated phases using flux and source identity", () => {
  const x = Float64Array.from([-0.1, 0, 0, 0.1]),
    y = Float64Array.from([1, 0.98, 1.01, 1]);
  expect(nearestAnalysisPoint(x, y, 0, 0.981, 200, 2000)).toBe(1);
  expect(nearestAnalysisPoint(x, y, 0, 1.009, 200, 2000)).toBe(2);
});

test("custom folding periods accept full-precision days and reject invalid or overflowing values", () => {
  expect(parseCustomPeriod(" 2.718281828459045 ")).toBe(2.718281828459045);
  expect(parseCustomPeriod("3.75e-2")).toBe(0.0375);
  for (const value of ["", " ", "0", "-2", "NaN", "Infinity", "invalid", "1e309", "1e308"])
    expect(typeof parseCustomPeriod(value)).toBe("string");
});

test("analysis inputs follow explicit focus among visible layers", () => {
  const obs: FitsObservation = {
    ...observation(),
    series: [
      { name: "Other", unit: null, flux: Float64Array.of(1, 2, 3, 4, 5) },
      {
        name: "PLD Flux",
        unit: null,
        flux: Float64Array.of(5, 4, 3, 2, 1),
        processing: { method: "pld", status: "ready" },
      },
    ],
  };
  const config = defaultLayerConfig("sap", obs);
  const layer = { id: 7, name: "Custom aperture", config };
  const flux = Float64Array.of(2, 4, 6, 8, 10);
  const extracted = new Map([[layerConfigCacheKey(config), { status: "ready" as const, flux }]]);
  const cache = new LayerSnapshotCache(obs);
  const activeSource = (hidden: string[], activeId: string | null) => {
    cache.update(
      {
        layers: [layer],
        selectedPixels: new Map(),
        hiddenLayers: new Set(hidden),
        activeLayerId: activeId,
        hideFlagged: false,
        previewConfig: null,
      },
      extracted,
    );
    return cache.getSnapshot().activeLayer;
  };
  expect(activeSource(["source:PLD Flux"], "aperture:7")?.data.status).toBe("ready");
  const active = cache.getSnapshot().activeLayer!;
  if (active.data.status !== "ready") throw new Error("Missing curve");
  expect(active.data.raw.flux).toBe(flux);
  expect(activeSource([], null)).toBeNull();
});

test("chart navigation starts at the first point and respects sorted-row boundaries", () => {
  expect(analysisPointIndexForKey("ArrowRight", null, 4)).toBe(0);
  expect(analysisPointIndexForKey("ArrowLeft", null, 4)).toBe(3);
  expect(analysisPointIndexForKey("ArrowRight", 3, 4)).toBe(3);
  expect(analysisPointIndexForKey("ArrowLeft", 0, 4)).toBe(0);
  expect(analysisPointIndexForKey("ArrowRight", 1, 4)).toBe(2);
  expect(analysisPointIndexForKey("Home", 2, 4)).toBe(0);
  expect(analysisPointIndexForKey("End", 2, 4)).toBe(3);
  expect(analysisPointIndexForKey("ArrowRight", null, 0)).toBeNull();
  expect(analysisPointIndexForKey("Tab", 2, 4)).toBeNull();
});

test("inactive BLS and flatten drafts preserve applied settings without blocking Lomb–Scargle", () => {
  const previous = { ...blsOptions, method: "lomb-scargle" as const, flatten: false };
  const draft = periodogramSettingsDraft(previous, false, "line");
  draft.durations = "invalid, unused";
  draft.windowLength = "";
  const parsed = parsePeriodogramSettings(draft, previous);
  expect(parsed.valid).toBe(true);
  if (!parsed.valid) throw new Error("Inactive fields blocked submission");
  expect(parsed.search).toBe(previous);
  expect(parsed.search.durations).toBe(previous.durations);
  expect(parsed.search.windowLength).toBe(previous.windowLength);
  expect(previous.durations).toEqual([0.1, 0.2]);
});

test("active settings identify invalid fields and reject unusable ranges and durations", () => {
  const draft = periodogramSettingsDraft({ ...blsOptions, flatten: true }, false, "line");
  draft.minimumPeriod = "2";
  draft.maximumPeriod = "1";
  draft.windowLength = "100";
  draft.durations = "0.1, invalid";
  draft.frequencyFactor = "0";
  const parsed = parsePeriodogramSettings(draft, blsOptions);
  expect(parsed.valid).toBe(false);
  if (parsed.valid) throw new Error("Invalid active settings were accepted");
  expect(parsed.errors.maximumPeriod).toContain("exceed minimum");
  expect(parsed.errors.windowLength).toContain("odd integer");
  expect(parsed.errors.durations).toContain("positive transit durations");
  expect(parsed.errors.frequencyFactor).toContain("positive number");

  const invalidDuration = parsePeriodogramSettings(
    { ...periodogramSettingsDraft(blsOptions, false, "line"), minimumPeriod: "0.05" },
    blsOptions,
  );
  expect(invalidDuration.valid).toBe(false);
  if (!invalidDuration.valid)
    expect(invalidDuration.errors.durations).toContain("shorter than minimum");
});

test("display-only settings retain the search reference and manual candidate", async () => {
  const store = new StudioStore({ loadObservation: async () => null });
  await store.actions.addDataset(new File([], "settings.fits"), null, new AbortController().signal);
  store.actions.configureAnalysis({ selectedIndex: 20 });
  const previous = selectActiveDataset(store.getSnapshot())!.analysis!;
  const draft = periodogramSettingsDraft(previous.search, previous.hideFlagged, "scatter");
  const parsed = parsePeriodogramSettings(draft, previous.search);
  expect(parsed.valid).toBe(true);
  if (!parsed.valid) throw new Error("Display-only edit was rejected");
  expect(parsed.search).toBe(previous.search);
  store.actions.configureAnalysis({
    search: parsed.search,
    hideFlagged: parsed.hideFlagged,
    periodogramMode: parsed.periodogramMode,
  });
  const next = selectActiveDataset(store.getSnapshot())!.analysis!;
  expect(next.selectedIndex).toBe(20);
  expect(next.periodogramMode).toBe("scatter");
  store.dispose();
});

test("blank bounds remain automatic while applied quality and processing edits are retained", () => {
  const draft = periodogramSettingsDraft(blsOptions, false, "line");
  draft.minimumPeriod = " ";
  draft.maximumPeriod = "";
  draft.hideFlagged = true;
  draft.flatten = true;
  draft.windowLength = "51";
  draft.durations = "0.05, 0.15";
  const parsed = parsePeriodogramSettings(draft, blsOptions);
  expect(parsed.valid).toBe(true);
  if (!parsed.valid) throw new Error("Valid settings were rejected");
  expect(parsed.search).not.toBe(blsOptions);
  expect(parsed.search.minimumPeriod).toBeUndefined();
  expect(parsed.search.maximumPeriod).toBeUndefined();
  expect(parsed.search.windowLength).toBe(51);
  expect(parsed.search.durations).toEqual([0.05, 0.15]);
  expect(parsed.hideFlagged).toBe(true);
});

test("unrelated extraction changes retain processed data references", () => {
  const obs = observation();
  obs.series = [{ name: "FLUX", unit: null, flux: Float64Array.of(1, 2, 3, 4, 5) }];
  const config = defaultLayerConfig("sap", obs);
  const cache = new LayerSnapshotCache(obs);
  const input = {
    layers: [{ id: 1, name: "Other", config }],
    selectedPixels: new Map<number, string>(),
    hiddenLayers: new Set<string>(),
    activeLayerId: "source:FLUX",
    hideFlagged: false,
    previewConfig: null,
  };
  cache.update(input, new Map());
  const first = cache.getSnapshot().activeLayer!;
  const prepared = cache.getAnalysisInput();
  cache.update(
    input,
    new Map([[layerConfigCacheKey(config), { status: "ready", flux: new Float64Array(5) }]]),
  );
  expect(cache.getSnapshot().activeLayer).toBe(first);
  expect(cache.getAnalysisInput()).toBe(prepared);
});
