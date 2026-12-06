import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { defaultLayerConfig } from "../src/features/studio/model/light-curve-layer";
import { defaultPeriodAnalysis } from "../src/features/studio/model/period-analysis";
import { LayerExtractionStore } from "../src/features/studio/state/layer-extraction-store";
import type { LayerExtractionWorker } from "../src/features/studio/state/layer-extraction-store";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import type { PeriodAnalysisWorker } from "../src/features/studio/state/period-analysis-store";
import { selectActiveDataset, StudioStore } from "../src/features/studio/state/studio-store";
import type { LayerWorkerRequest } from "../src/features/studio/workers/layer-extraction-protocol";
import type { PeriodAnalysisRequest } from "../src/features/studio/workers/period-analysis-protocol";
import type { PeriodSearchResult } from "../src/lib/periodogram/period-search/period-search-types";

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function observation(): FitsObservation {
  return {
    time: Float64Array.of(0, 1, 2, 3, 4, 5, NaN, 7),
    timeUnit: "h",
    timeLabel: "hours",
    series: [
      { name: "A", unit: "e-/s", flux: Float64Array.of(10, 11, 12, 10, NaN, 13, 14, 15) },
      { name: "B", unit: null, flux: Float64Array.of(20, 21, 20, 22, 21, 20, 23, 22) },
    ],
    quality: { name: "QUALITY", flags: Float64Array.of(0, 1, 2, 0, 0, 0, 0, 0) },
    aperture: null,
    pixelFrames: {
      width: 2,
      height: 1,
      unit: "e-/s",
      values: Float64Array.from({ length: 16 }, (_, i) => i + 1),
      cadenceRows: Uint32Array.of(7, 6, 5, 4, 3, 2, 1, 0),
      median: Float64Array.of(5, 6),
      min: 1,
      max: 16,
    },
  };
}

/** Transport is adversarial; scientific payloads are fixtures, not numerical evidence. */
async function scenario() {
  const obs = observation();
  const periods: { worker: PeriodAnalysisWorker; request: PeriodAnalysisRequest }[] = [];
  const extractions: {
    worker: LayerExtractionWorker;
    request: Extract<LayerWorkerRequest, { type: "extract" }>;
  }[] = [];
  const retired: PeriodAnalysisStore[] = [];
  const origin = new WeakMap<PeriodSearchResult, PeriodAnalysisRequest>();
  const store = new StudioStore({
    loadObservation: async () => obs,
    createAnalysisStore: () =>
      new PeriodAnalysisStore(() => {
        const worker: PeriodAnalysisWorker = {
          onmessage: null,
          onerror: null,
          onmessageerror: null,
          postMessage: (request) => periods.push({ worker, request }),
          terminate() {}, // Deliberately keep callbacks callable after termination.
        };
        return worker;
      }),
    createExtractionStore: (value) =>
      new LayerExtractionStore(value, () => {
        const worker: LayerExtractionWorker = {
          onmessage: null,
          onerror: null,
          onmessageerror: null,
          postMessage: (request) => {
            if (request.type === "extract") extractions.push({ worker, request });
          },
          terminate() {},
        };
        return worker;
      }),
  });
  let observations = 0;
  function invariant() {
    observations++;
    const state = store.getSnapshot();
    check(
      state.activeId === null || state.datasets.some((d) => d.id === state.activeId),
      "dataset focus must exist",
    );
    for (const dataset of state.datasets) {
      const layers = store.getLayerSnapshot(dataset.id);
      const active = layers.activeLayer;
      check(dataset.activeLayerId === (active?.id ?? null), "saved/derived focus");
      check(
        !active || (active.visible && layers.layers.includes(active)),
        "active must be committed and visible",
      );
      check(
        layers.layers.every((layer) => layer.origin !== "preview"),
        "preview is never committed",
      );
      check(
        layers.visibleLayerCount === layers.layers.filter((layer) => layer.visible).length,
        "visible count",
      );
      check(
        Boolean(active) === Boolean(layers.visibleLayerCount),
        "focus exists iff a visible layer exists",
      );
      const settings = dataset.analysis ?? defaultPeriodAnalysis;
      const input = store.getAnalysisInput(dataset.id).curve;
      const analysis = store.getAnalysisStore(dataset.id)!;
      check(
        analysis.matches(input, settings.search),
        "analysis must target the current input/settings, including inactive datasets",
      );
      if (active?.data.status === "ready") {
        check(input, "recognized time unit supplies analysis input");
        const {
          raw,
          processed: { curve, points },
        } = active.data;
        check(
          input.flux === curve.flux && input.sourceIndices === curve.sourceIndices,
          "analysis shares processed samples",
        );
        check(
          input.fluxError === curve.fluxError && input.fluxUnit === active.unit,
          "uncertainties and units follow input",
        );
        check(
          points.length === curve.time.length && points.length === input.time.length,
          "equal column lengths",
        );
        for (let i = 0; i < points.length; i++) {
          const point = points[i];
          check(
            curve.sourceIndices[i] === point.index &&
              (i === 0 || points[i - 1].index < point.index),
            "stable cadence identity/order",
          );
          check(
            curve.time[i] === obs.time[point.index] && curve.flux[i] === raw.flux[point.index],
            "raw-to-processed alignment",
          );
          check(
            curve.flux[i] === point.flux && curve.time[i] === point.time,
            "chart-to-processed alignment",
          );
          check(input.time[i] === curve.time[i] * (1 / 24), "native hours become analysis days");
          check(Number.isFinite(point.flux) && Number.isFinite(point.time), "finite samples only");
          check(
            !settings.hideFlagged ||
              !(obs.quality!.flags[point.index] & (settings.qualityBitmask ?? 0xffffffff)),
            "quality selection",
          );
          if (raw.fluxError)
            check(Object.is(curve.fluxError![i], raw.fluxError[point.index]), "error alignment");
        }
      } else check(input === null, "pending/unavailable/absent layers cannot supply old samples");
      const published = analysis.getSnapshot();
      if (!input) check(published.status === "idle", "missing input invalidates published results");
      if (published.status === "ready") {
        const job = origin.get(published.result);
        check(
          job?.input === input && job?.options === settings.search,
          "ready result belongs to the current request",
        );
      }
    }
    for (const analysis of retired)
      check(analysis.getSnapshot().status === "idle", "removed dataset cannot publish");
  }
  store.subscribe(invariant);
  for (const name of ["A", "B"]) {
    await store.actions.addDataset(new File([], name), null, new AbortController().signal);
    store.getAnalysisStore(store.getSnapshot().activeId)!.subscribe(invariant);
    store.getExtractionStore(store.getSnapshot().activeId)!.subscribe(invariant);
    store.actions.configureAnalysis({
      search: { ...defaultPeriodAnalysis.search, flatten: false },
    });
    store.actions.createLayer("Custom", defaultLayerConfig("sap", obs, [0]));
  }
  function period(index: number, error = false) {
    const job = periods.at(index);
    if (!job) return;
    const result: PeriodSearchResult = {
      curve: structuredClone(job.request.input),
      period: Float64Array.of(1, 2),
      power: Float64Array.of(0.1, 0.9),
      transitTime: Float64Array.of(0, 0),
      duration: Float64Array.of(0.1, 0.1),
      bestIndex: 1,
      weighting: "unweighted",
      warnings: [],
    };
    origin.set(result, job.request);
    job.worker.onmessage!({
      data: error ? { id: job.request.id, error: "fixture" } : { id: job.request.id, result },
    } as MessageEvent);
  }
  function extraction(index: number, error = false) {
    const job = extractions.at(index);
    if (!job) return;
    job.worker.onmessage!({
      data: {
        id: job.request.id,
        key: job.request.key,
        ...(error
          ? { type: "error", message: "fixture" }
          : {
              type: "result",
              flux: Float64Array.from(
                obs.time,
                (_, i) => i + 30 + (job.request.config.customPixels?.[0] ?? 0),
              ),
              fluxError: new Float64Array(obs.time.length).fill(0.1),
              aperturePixels: job.request.config.customPixels,
            }),
      },
    } as MessageEvent);
  }
  const current = () => selectActiveDataset(store.getSnapshot());
  const remove = (id: number) => {
    const analysis = store.getAnalysisStore(id);
    if (analysis) retired.push(analysis);
    store.actions.removeDataset(id);
  };
  const actions: Record<string, () => void> = {
    "dataset A": () => store.actions.activateDataset(0),
    "dataset B": () => store.actions.activateDataset(1),
    "no dataset": () => store.actions.activateDataset(null),
    "remove A": () => remove(0),
    "remove B": () => remove(1),
    "source A": () => store.actions.activateLayer("source:A"),
    "source B": () => store.actions.activateLayer("source:B"),
    custom: () => store.actions.activateLayer("aperture:1"),
    pixel: () => store.actions.selectPixels([0, 1, -1, 2, NaN], "replace"),
    "clear pixel": () => store.actions.clearPixelSelection(),
    visibility: () => store.actions.toggleLayer(current()?.activeLayerId ?? "missing"),
    clipping: () => store.actions.toggleOutliers(current()?.activeLayerId ?? "missing"),
    quality: () =>
      store.actions.configureAnalysis({ hideFlagged: !current()?.analysis?.hideFlagged }),
    bitmask: () =>
      store.actions.configureAnalysis({
        qualityBitmask: current()?.analysis?.qualityBitmask === 1 ? 2 : 1,
      }),
    search: () =>
      store.actions.configureAnalysis({
        search: { ...(current()?.analysis ?? defaultPeriodAnalysis).search, maximumPeriod: 3 },
      }),
    candidate: () => store.actions.configureAnalysis({ selectedIndex: 1, customPeriod: 2.5 }),
    display: () =>
      store.actions.configureAnalysis({
        periodogramMode: "scatter",
        customEpoch: 0.4,
        binMinutes: 5,
      }),
    aperture: () =>
      store.actions.saveAperture(
        { name: "Edit", pixels: [1], origin: { kind: "manual" } },
        { applyToLayer: true },
      ),
    "remove layer": () => store.actions.removeLayer(1),
    preview: () => store.actions.setAperturePreview([1]),
    "period first": () => period(0),
    "period last": () => period(-1),
    "period error": () => period(-1, true),
    "extract first": () => extraction(0),
    "extract last": () => extraction(-1),
    "extract error": () => extraction(-1, true),
    "old runtime error": () => periods[0]?.worker.onerror!({} as ErrorEvent),
    "runtime error": () => periods.at(-1)?.worker.onmessageerror!({} as MessageEvent),
  };
  return { store, actions, invariant, observations: () => observations };
}

test("all four-event schedules of switches, edits, removal and reordered worker replies preserve publication invariants", async () => {
  const alphabet = [
    "dataset A",
    "dataset B",
    "remove A",
    "pixel",
    "aperture",
    "period first",
    "period last",
    "extract first",
  ];
  let schedules = 0;
  for (let code = 0; code < alphabet.length ** 4; code++) {
    const run = await scenario();
    const trace: string[] = [];
    try {
      let value = code;
      for (let depth = 0; depth < 4; depth++) {
        const action = alphabet[value % alphabet.length];
        value = Math.floor(value / alphabet.length);
        trace.push(action);
        run.actions[action]();
        run.invariant();
      }
      schedules++;
    } catch (cause) {
      throw new Error(`Schedule: ${trace.join(" → ")}`, { cause });
    } finally {
      run.store.dispose();
    }
  }
  expect(schedules).toBe(4096);
}, 30000);

test("seeded long histories exercise ABA, filtering, duplicate/error callbacks and removal at every notification", async () => {
  let observed = 0;
  for (let seed = 1; seed <= 64; seed++) {
    const run = await scenario();
    const names = Object.keys(run.actions);
    const trace: string[] = [];
    let random = seed;
    try {
      for (let step = 0; step < 100; step++) {
        random = (Math.imul(random, 1664525) + 1013904223) >>> 0;
        // Remove only late in a history so most steps exercise live workers.
        const choices = step < 80 ? names.filter((name) => !name.startsWith("remove")) : names;
        const action = choices[random % choices.length];
        trace.push(action);
        run.actions[action]();
        run.invariant();
      }
      observed += run.observations();
    } catch (cause) {
      throw new Error(`Seed ${seed}: ${trace.join(" → ")}`, { cause });
    } finally {
      run.store.dispose();
    }
  }
  expect(observed).toBeGreaterThan(6400);
}, 30000);
