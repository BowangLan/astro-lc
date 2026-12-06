import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { defaultLayerConfig } from "../src/features/studio/model/light-curve-layer";
import type { ActiveLayerConfig } from "../src/features/studio/model/light-curve-layer";
import { defaultPeriodAnalysis } from "../src/features/studio/model/period-analysis";
import {
  layerChartSeries,
  layerHistogram,
  layerApertureLabel,
} from "../src/features/studio/model/layer-chart-data";
import { LayerExtractionStore } from "../src/features/studio/state/layer-extraction-store";
import type { LayerExtractionWorker } from "../src/features/studio/state/layer-extraction-store";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import type { PeriodAnalysisWorker } from "../src/features/studio/state/period-analysis-store";
import { StudioStore, selectActiveDataset } from "../src/features/studio/state/studio-store";
import type { LayerWorkerRequest } from "../src/features/studio/workers/layer-extraction-protocol";
import type { PeriodAnalysisRequest } from "../src/features/studio/workers/period-analysis-protocol";
import { searchPeriods } from "../src/lib/periodogram/period-search/period-search";
import { foldLightCurve } from "../src/lib/lightcurve/fold/fold-lightcurve";

function observation(): FitsObservation {
  const time = Float64Array.from({ length: 120 }, (_, i) => i * 0.1);
  return {
    target: "Layer regression",
    time,
    timeLabel: "days",
    timeUnit: "d",
    series: [
      {
        name: "PLD Flux",
        unit: "e-/s",
        flux: Float64Array.from(time, (t) => 10 + Math.sin(t)),
        processing: { method: "pld", status: "ready" },
      },
      { name: "SAP_FLUX", unit: "e-/s", flux: Float64Array.from(time, (t) => 20 + Math.cos(t)) },
    ],
    quality: { name: "QUALITY", flags: Float64Array.from(time, (_, i) => (i === 5 ? 1 : 0)) },
    aperture: null,
    pixelFrames: {
      width: 2,
      height: 1,
      unit: "e-/s",
      values: Float64Array.from({ length: 240 }, (_, i) => 10 + Math.sin(i)),
      cadenceRows: Uint32Array.from(time, (_, i) => i),
      median: Float64Array.of(10, 10),
      min: 9,
      max: 11,
    },
  };
}

async function setup(obs = observation()) {
  const extractionRuntimes: {
    worker: LayerExtractionWorker;
    messages: LayerWorkerRequest[];
    terminated: boolean;
  }[] = [];
  const jobs: {
    worker: PeriodAnalysisWorker;
    request: PeriodAnalysisRequest;
    terminated: boolean;
  }[] = [];
  const store = new StudioStore({
    loadObservation: async () => obs,
    createExtractionStore: (value) => {
      const runtime = {
        worker: null as unknown as LayerExtractionWorker,
        messages: [] as LayerWorkerRequest[],
        terminated: false,
      };
      runtime.worker = {
        onmessage: null,
        onerror: null,
        postMessage: (message) => runtime.messages.push(message),
        terminate() {
          runtime.terminated = true;
        },
      };
      extractionRuntimes.push(runtime);
      return new LayerExtractionStore(value, () => runtime.worker);
    },
    createAnalysisStore: () =>
      new PeriodAnalysisStore(() => {
        const worker: PeriodAnalysisWorker = {
          onmessage: null,
          onerror: null,
          postMessage: (request) => jobs.push({ worker, request, terminated: false }),
          terminate: () => {
            for (const job of jobs) if (job.worker === worker) job.terminated = true;
          },
        };
        return worker;
      }),
  });
  await store.actions.addDataset(new File([], "test.fits"), null, new AbortController().signal);
  store.actions.configureAnalysis({
    search: {
      ...defaultPeriodAnalysis.search,
      method: "lomb-scargle",
      flatten: false,
      minimumPeriod: 0.5,
      maximumPeriod: 5,
      frequencyFactor: 1,
    },
  });
  const extractionWorker = extractionRuntimes[0].worker;
  const extractionMessages = extractionRuntimes[0].messages;
  const dataset = () => selectActiveDataset(store.getSnapshot())!;
  const analysis = () => store.getAnalysisStore(dataset().id)!;
  function extract(
    flux: Float64Array,
    request = extractionMessages.findLast((m) => m.type === "extract")!,
  ) {
    if (request.type !== "extract") throw new Error("Missing extraction request");
    extractionWorker.onmessage!({
      data: {
        type: "result",
        id: request.id,
        key: request.key,
        flux,
        fluxError: new Float64Array(flux.length).fill(0.1),
        aperturePixels: request.config.customPixels,
      },
    } as MessageEvent);
  }
  function finish(job = jobs.at(-1)!) {
    const result = searchPeriods(job.request.input, job.request.options);
    job.worker.onmessage!({ data: { id: job.request.id, result } } as MessageEvent);
    return result;
  }
  return {
    store,
    obs,
    jobs,
    dataset,
    analysis,
    extract,
    finish,
    extractionMessages,
    extractionWorker,
    extractionRuntimes,
  };
}

const draft = (pixels: number[]) => ({
  name: "Committed mask",
  pixels,
  origin: { kind: "manual" as const },
});

test("custom folding periods preserve the search result and remain scoped to the open dataset", async () => {
  const { store, dataset, analysis, finish, jobs } = await setup();
  try {
    finish();
    store.actions.configureAnalysis({ selectedIndex: 2 });
    const firstId = dataset().id;
    const previous = analysis().getSnapshot();
    const search = dataset().analysis!.search;
    const count = jobs.length;
    store.actions.configureAnalysis({ customPeriod: 2.718281828459045 });
    store.actions.configureAnalysis({ periodogramMode: "scatter" });
    store.actions.configureAnalysis({ foldedFluxMode: "line" });
    store.actions.selectCadence(7);
    expect(dataset().analysis!.foldedFluxMode).toBe("line");
    expect(dataset().analysis!.customPeriod).toBe(2.718281828459045);
    expect(dataset().analysis!.selectedIndex).toBe(2);
    expect(dataset().analysis!.search).toBe(search);
    expect(analysis().getSnapshot()).toBe(previous);
    expect(jobs).toHaveLength(count);
    await store.actions.addDataset(new File([], "second.fits"), null, new AbortController().signal);
    expect(dataset().analysis?.customPeriod ?? null).toBeNull();
    store.actions.activateDataset(firstId);
    expect(dataset().analysis!.customPeriod).toBe(2.718281828459045);
    expect(dataset().analysis!.foldedFluxMode).toBe("line");
    expect(analysis().getSnapshot()).toBe(previous);
    store.actions.configureAnalysis({ customPeriod: null });
    expect(dataset().analysis!.customPeriod).toBeNull();
    expect(dataset().analysis!.selectedIndex).toBe(2);
    expect(analysis().getSnapshot()).toBe(previous);
  } finally {
    store.dispose();
  }
});

test("selecting a trial, maximum power, or a new analysis input clears custom folding periods", async () => {
  const { store, dataset, finish } = await setup();
  try {
    finish();
    store.actions.configureAnalysis({ customPeriod: 2.5 });
    store.actions.configureAnalysis({ selectedIndex: 3 });
    expect(dataset().analysis!.customPeriod).toBeNull();
    expect(dataset().analysis!.selectedIndex).toBe(3);
    store.actions.configureAnalysis({ customPeriod: 2.5 });
    store.actions.configureAnalysis({ selectedIndex: null });
    expect(dataset().analysis!.customPeriod).toBeNull();
    store.actions.configureAnalysis({ customPeriod: 2.5 });
    store.actions.configureAnalysis({ hideFlagged: true });
    expect(dataset().analysis!.customPeriod).toBeNull();
    store.actions.configureAnalysis({ customPeriod: 2.5 });
    store.actions.toggleLayer("source:SAP_FLUX");
    expect(dataset().activeLayerId).toBe("source:SAP_FLUX");
    expect(dataset().analysis!.customPeriod).toBeNull();
  } finally {
    store.dispose();
  }
});

test("applying aperture to the active imported layer replaces flux and recomputes both derivations without chart effects", async () => {
  const { store, obs, jobs, dataset, analysis, extract, finish } = await setup();
  try {
    finish();
    store.actions.configureAnalysis({ selectedIndex: 2 });
    const id = dataset().activeLayerId;
    const original = obs.series[0].flux.slice();
    store.actions.openApertureBuilder();
    store.actions.setAperturePreview([1]);
    expect(analysis().getSnapshot().status).toBe("ready");
    expect(dataset().layerOverrides).toBeUndefined();
    store.actions.saveAperture(draft([1]), { applyToLayer: true });
    expect(dataset().activeLayerId).toBe(id);
    expect(dataset().layerOverrides?.get(id!)?.config.method).toBe("pld");
    expect(dataset().analysis?.selectedIndex).toBeNull();
    expect(analysis().getSnapshot().status).toBe("idle");
    expect(store.getLayerSnapshot(dataset().id).layers.find((s) => s.id === id)?.data.status).toBe(
      "pending",
    );
    const flux = Float64Array.from(obs.time, (t) => 20 + Math.sin((2 * Math.PI * t) / 1.7));
    extract(flux);
    expect(analysis().getSnapshot().status).toBe("pending");
    expect(jobs.at(-1)!.request.input.flux).toEqual(flux);
    const result = finish();
    expect(analysis().getSnapshot().status).toBe("ready");
    const folded = foldLightCurve(
      result.curve,
      result.period[result.bestIndex],
      result.transitTime[result.bestIndex],
    );
    expect([...folded.flux].sort()).toEqual([...flux].sort());
    expect([...folded.sourceIndices].sort((a, b) => a - b)).toEqual([...flux.keys()]);
    expect(obs.series[0].flux).toEqual(original);
  } finally {
    store.dispose();
  }
});

test("layer clipping and quality edits use the same retained cadences in main, periodogram and folded flux", async () => {
  const { store, obs, jobs, dataset, analysis, extract, finish } = await setup();
  try {
    store.actions.createLayer("Edited SAP", defaultLayerConfig("sap", obs, [0]));
    const flux = Float64Array.from(obs.time, (t) => 10 + 0.01 * Math.sin((2 * Math.PI * t) / 2));
    flux[40] = 1000;
    extract(flux);
    finish();
    store.actions.toggleLayer("source:SAP_FLUX"); // compare without losing the edited layer
    store.actions.activateLayer("aperture:1");
    store.actions.configureAnalysis({ selectedIndex: 3 });
    store.actions.toggleOutliers("aperture:1");
    expect(dataset().activeLayerId).toBe("aperture:1");
    expect(dataset().analysis?.selectedIndex).toBeNull();
    expect(analysis().getSnapshot().status).toBe("pending");
    store.actions.configureAnalysis({ hideFlagged: true });
    const layer = store.getLayerSnapshot(dataset().id).activeLayer!;
    const expected = layerChartSeries(layer, false)!;
    const input = jobs.at(-1)!.request.input;
    expect([...input.sourceIndices]).toEqual(expected.points.map((point) => point.index));
    expect(layerHistogram(layer).count).toBe(expected.points.length);
    expect(layerHistogram(layer).bins.reduce((sum, bin) => sum + bin.count, 0)).toBe(
      expected.points.length,
    );
    expect(layerApertureLabel(layer)).toBe("Edited SAP · SAP · 1 pixel");
    expect(layer.pixelDisplayMask).toEqual([0]);
    expect([...input.sourceIndices]).not.toContain(40);
    expect([...input.sourceIndices]).not.toContain(5);
    const result = finish();
    const folded = foldLightCurve(result.curve, result.period[result.bestIndex]);
    expect([...folded.sourceIndices].sort((a, b) => a - b)).toEqual([...input.sourceIndices]);
    const count = jobs.length;
    store.actions.renameLayer(1, "Only a label");
    store.actions.selectCadence(7);
    store.actions.configureAnalysis({ periodogramMode: "scatter", selectedIndex: 4 });
    expect(jobs).toHaveLength(count);
    expect(dataset().analysis?.selectedIndex).toBe(4);
    store.actions.toggleOutliers("aperture:1");
    expect(jobs.at(-1)!.request.input.sourceIndices).toContain(40);
    expect(jobs.at(-1)!.request.input.sourceIndices).not.toContain(5);
  } finally {
    store.dispose();
  }
});

test("rapid aperture edits keep the layer identity and reject obsolete extraction and period replies", async () => {
  const { store, obs, jobs, dataset, analysis, extract, finish, extractionMessages } =
    await setup();
  try {
    store.actions.createLayer("SAP", defaultLayerConfig("sap", obs, [0]));
    const first = extractionMessages.at(-1)!;
    store.actions.saveAperture(draft([1]), { applyToLayer: true });
    const before = jobs.length;
    extract(
      Float64Array.from(obs.time, (t) => 10 + Math.sin(t)),
      first,
    );
    expect(jobs).toHaveLength(before);
    const newFlux = Float64Array.from(obs.time, (t) => 10 + Math.cos(t));
    extract(newFlux);
    const stale = jobs.at(-1)!;
    expect(dataset().layers).toHaveLength(1);
    expect(dataset().layers![0].config.customPixels).toEqual([1]);
    store.actions.toggleOutliers("aperture:1");
    expect(stale.terminated).toBe(true);
    finish(stale);
    expect(analysis().getSnapshot().status).toBe("pending");
    finish();
    expect(analysis().getSnapshot().status).toBe("ready");
    store.actions.saveAperture(draft([0]), { applyToLayer: true });
    expect(dataset().layers).toHaveLength(1);
    expect(dataset().activeLayerId).toBe("aperture:1");
    expect(dataset().outlierLayers?.has("aperture:1")).toBe(true);
    expect(dataset().layers![0].config.method).toBe("sap");
  } finally {
    store.dispose();
  }
});

test("focus and settings survive dataset switches, and removed/hidden active layers fall back to a visible layer", async () => {
  const { store, obs, jobs, dataset } = await setup();
  try {
    const firstId = dataset().id;
    store.actions.createLayer("SAP", defaultLayerConfig("sap", obs, [0]));
    store.actions.toggleOutliers("aperture:1");
    store.actions.configureAnalysis({ hideFlagged: true });
    await store.actions.addDataset(new File([], "second.fits"), null, new AbortController().signal);
    expect(dataset().activeLayerId).toBe("source:PLD Flux");
    expect(dataset().outlierLayers).toBeUndefined();
    store.actions.activateDataset(firstId);
    expect(dataset().activeLayerId).toBe("aperture:1");
    expect(dataset().outlierLayers?.has("aperture:1")).toBe(true);
    expect(dataset().analysis?.hideFlagged).toBe(true);
    store.actions.removeLayer(1);
    expect(dataset().activeLayerId).toBe("source:PLD Flux");
    store.actions.toggleLayer("source:PLD Flux");
    expect(dataset().activeLayerId).toBeNull();
    const before = jobs.length;
    store.actions.activateLayer("missing");
    expect(dataset().activeLayerId).toBeNull();
    expect(jobs).toHaveLength(before);
    store.actions.toggleLayer("source:SAP_FLUX");
    expect(dataset().activeLayerId).toBe("source:SAP_FLUX");
  } finally {
    store.dispose();
  }
});

for (const method of ["sap", "pld", "sff"] as const) {
  test(`applying an aperture preserves ${method} configuration and cancellation never commits a draft`, async () => {
    const { store, obs, dataset } = await setup();
    try {
      const config: ActiveLayerConfig = defaultLayerConfig(method, obs, [0]);
      store.actions.createLayer("Configured", config);
      store.actions.openApertureBuilder();
      store.actions.setAperturePreview([1]);
      store.actions.cancelApertureBuilder();
      expect(dataset().layers![0].config).toBe(config);
      store.actions.saveAperture(draft([1])); // saving a reusable mask is also independent of applying it
      expect(dataset().layers![0].config).toBe(config);
      store.actions.saveAperture(draft([1]), { applyToLayer: true });
      expect(dataset().layers![0].config).toEqual({
        ...config,
        apertureMask: "custom",
        customPixels: [1],
      });
      expect(dataset().activeLayerId).toBe("aperture:1");
    } finally {
      store.dispose();
    }
  });
}

test("unrelated extraction completion keeps the active result and a failed active extraction clears it", async () => {
  const {
    store,
    obs,
    jobs,
    dataset,
    analysis,
    extract,
    finish,
    extractionMessages,
    extractionWorker,
  } = await setup();
  try {
    store.actions.createLayer("Comparison", defaultLayerConfig("sap", obs, [0]));
    store.actions.activateLayer("source:PLD Flux");
    finish();
    store.actions.configureAnalysis({ selectedIndex: 2 });
    const before = jobs.length;
    const previousResult = analysis().getSnapshot();
    extract(Float64Array.from(obs.time, (t) => 20 + Math.sin(t)));
    expect(jobs).toHaveLength(before);
    expect(analysis().getSnapshot()).toBe(previousResult);
    expect(dataset().analysis?.selectedIndex).toBe(2);
    store.actions.saveAperture(draft([1]), { applyToLayer: true });
    const request = extractionMessages.at(-1)!;
    if (request.type !== "extract") throw new Error("Missing extraction request");
    extractionWorker.onmessage!({
      data: {
        type: "error",
        id: request.id,
        key: request.key,
        message: "No usable pixel uncertainties",
      },
    } as MessageEvent);
    expect(analysis().getSnapshot().status).toBe("idle");
    const source = store
      .getLayerSnapshot(dataset().id)
      .layers.find((s) => s.id === dataset().activeLayerId)!;
    expect(source.data.status).toBe("unavailable");
    expect(source.data.status === "unavailable" ? source.data.message : null).toBe(
      "No usable pixel uncertainties",
    );
    expect("processed" in source.data).toBe(false);
    expect(dataset().analysis?.selectedIndex).toBeNull();
  } finally {
    store.dispose();
  }
});

test("analysis notifications observe saved identity, processed snapshot, input and reset selection atomically", async () => {
  const { store, obs, dataset, analysis, extract } = await setup();
  try {
    store.actions.createLayer("A", defaultLayerConfig("sap", obs, [0]));
    store.actions.configureAnalysis({ selectedIndex: 3 });
    let observations = 0;
    const unsubscribe = analysis().subscribe(() => {
      if (analysis().getSnapshot().status !== "pending") return;
      const active = store.getLayerSnapshot(dataset().id).activeLayer!;
      expect(dataset().activeLayerId).toBe(active.id);
      expect(dataset().analysis?.selectedIndex).toBeNull();
      expect(active.data.status).toBe("ready");
      if (active.data.status !== "ready") throw new Error("Missing ready data");
      expect(store.getAnalysisInput(dataset().id).curve!.sourceIndices).toBe(
        active.data.processed.curve.sourceIndices,
      );
      observations++;
    });
    const before = store.getLayerSnapshot(dataset().id);
    const savedBefore = dataset();
    extract(Float64Array.from(obs.time, (t) => 10 + Math.sin(t)));
    expect(observations).toBe(1);
    expect(store.getLayerSnapshot(dataset().id)).not.toBe(before);
    expect(dataset()).not.toBe(savedBefore); // candidate reset is committed before notifications
    unsubscribe();
    store.actions.createLayer("B", defaultLayerConfig("sap", obs, [1]));
    store.actions.configureAnalysis({ selectedIndex: 4 });
    store.actions.saveAperture(draft([0, 1]), { applyToLayer: true });
    expect(dataset().analysis?.selectedIndex).toBeNull();
    store.actions.configureAnalysis({ selectedIndex: 4 });
    store.actions.createLayer("C", defaultLayerConfig("sap", obs, [1]));
    expect(dataset().analysis?.selectedIndex).toBeNull();
    store.actions.configureAnalysis({ selectedIndex: 4 });
    store.actions.activateLayer("aperture:2");
    expect(dataset().analysis?.selectedIndex).toBeNull();
  } finally {
    store.dispose();
  }
});

test("inactive extraction and removed-dataset replies cannot change the active published snapshot", async () => {
  const { store, obs, dataset, extractionRuntimes } = await setup();
  try {
    const aId = dataset().id;
    store.actions.createLayer("A", defaultLayerConfig("sap", obs, [0]));
    const a = extractionRuntimes[0];
    const aRequest = a.messages.at(-1)!;
    const aReply = a.worker.onmessage!;
    if (aRequest.type !== "extract") throw new Error("Missing A request");
    await store.actions.addDataset(new File([], "B.fits"), null, new AbortController().signal);
    store.actions.createLayer("B", defaultLayerConfig("sap", obs, [1]));
    const bId = dataset().id;
    expect(extractionRuntimes[1].worker).not.toBe(a.worker);
    const bSnapshot = store.getLayerSnapshot(bId);
    const bSaved = dataset();
    aReply({
      data: {
        type: "result",
        id: aRequest.id,
        key: aRequest.key,
        flux: Float64Array.from(obs.time, (t) => 10 + Math.sin(t)),
        aperturePixels: [0],
      },
    } as MessageEvent);
    expect(store.getLayerSnapshot(aId).activeLayer?.data.status).toBe("ready");
    expect(store.getLayerSnapshot(bId)).toBe(bSnapshot);
    expect(dataset()).toBe(bSaved);
    store.actions.activateDataset(aId);
    expect(store.getLayerSnapshot(aId).activeLayer?.data.status).toBe("ready");
    const removedAnalysis = store.getAnalysisStore(aId)!;
    let closedAfterCommit = false;
    const unsubscribe = removedAnalysis.subscribe(() => {
      if (removedAnalysis.getSnapshot().status !== "idle") return;
      expect(dataset().id).toBe(bId);
      expect(store.getLayerSnapshot(aId).activeLayer).toBeNull();
      expect(store.getLayerSnapshot(bId).activeLayer?.id).toBe(dataset().activeLayerId);
      closedAfterCommit = true;
    });
    store.actions.removeDataset(aId);
    expect(closedAfterCommit).toBe(true);
    unsubscribe();
    const afterRemoval = store.getLayerSnapshot(bId);
    const absent = store.getLayerSnapshot(aId);
    expect(a.terminated).toBe(true);
    aReply({
      data: { type: "error", id: aRequest.id, key: aRequest.key, message: "late" },
    } as MessageEvent);
    expect(store.getLayerSnapshot(bId)).toBe(afterRemoval);
    expect(store.getLayerSnapshot(aId)).toBe(absent);
    expect(store.getLayerSnapshot(null)).toBe(absent);
    store.dispose();
    expect(store.getLayerSnapshot(bId)).toBe(absent);
    aReply({
      data: { type: "error", id: aRequest.id, key: aRequest.key, message: "after dispose" },
    } as MessageEvent);
    expect(store.getLayerSnapshot(bId)).toBe(absent);
  } finally {
    store.dispose();
  }
});

test("unchanged active-pixel data survives removal of an unrelated pixel without restarting analysis", async () => {
  const { store, jobs, dataset, finish } = await setup();
  try {
    store.actions.selectPixels([0, 1], "replace");
    store.actions.activateLayer("pixel:0");
    finish();
    store.actions.configureAnalysis({ selectedIndex: 2 });
    const before = store.getLayerSnapshot(dataset().id).activeLayer!;
    const count = jobs.length;
    store.actions.removePixel(1);
    expect(store.getLayerSnapshot(dataset().id).activeLayer).toBe(before);
    expect(jobs).toHaveLength(count);
    expect(dataset().analysis?.selectedIndex).toBe(2);
    store.actions.selectCadence(4);
    expect(store.getLayerSnapshot(dataset().id).activeLayer).toBe(before);
  } finally {
    store.dispose();
  }
});

test("switching away from a diagnostic pixel reconciles the inactive dataset's saved focus and analysis", async () => {
  const { store, dataset, finish } = await setup();
  try {
    store.actions.selectPixels([0], "replace");
    finish();
    const aId = dataset().id;
    await store.actions.addDataset(new File([], "B.fits"), null, new AbortController().signal);
    const saved = store.getSnapshot().datasets.find((item) => item.id === aId)!;
    const snapshot = store.getLayerSnapshot(aId);
    expect(saved.activeLayerId).toBe(snapshot.activeLayer?.id ?? null);
    expect(snapshot.activeLayer?.visible).toBe(true);
    expect(
      store
        .getAnalysisStore(aId)!
        .matches(store.getAnalysisInput(aId).curve, saved.analysis!.search),
    ).toBe(true);
  } finally {
    store.dispose();
  }
});

test("inactive extraction publication schedules the input that its snapshot actually contains", async () => {
  const { store, obs, dataset, extract } = await setup();
  try {
    store.actions.createLayer("A", defaultLayerConfig("sap", obs, [0]));
    const aId = dataset().id;
    await store.actions.addDataset(new File([], "B.fits"), null, new AbortController().signal);
    extract(Float64Array.from(obs.time, (t) => 10 + Math.sin(t)));
    const saved = store.getSnapshot().datasets.find((item) => item.id === aId)!;
    expect(
      store
        .getAnalysisStore(aId)!
        .matches(store.getAnalysisInput(aId).curve, saved.analysis!.search),
    ).toBe(true);
    expect(store.getAnalysisStore(aId)!.getSnapshot().status).toBe("pending");
  } finally {
    store.dispose();
  }
});

test("fold settings are one dataset-scoped commit even when a subscriber switches datasets", async () => {
  const { store, dataset, analysis, finish } = await setup();
  try {
    const aId = dataset().id;
    finish();
    await store.actions.addDataset(new File([], "B.fits"), null, new AbortController().signal);
    finish();
    const bId = dataset().id;
    const bAnalysis = dataset().analysis;
    store.actions.activateDataset(aId);
    const settings = {
      ...dataset().analysis!,
      search: { ...dataset().analysis!.search, maximumPeriod: 4 },
      customPeriod: 2.3,
      customEpoch: 0.7,
      binMinutes: 5,
    };
    let observedPeriod: number | null | undefined;
    const unsubscribe = analysis().subscribe(() => {
      observedPeriod = dataset().analysis?.customPeriod;
      store.actions.activateDataset(bId);
    });
    store.actions.configureFoldedAnalysis(settings);
    unsubscribe();
    expect(observedPeriod).toBe(2.3);
    expect(dataset().id).toBe(bId);
    expect(dataset().analysis).toBe(bAnalysis);
    expect(
      store.getSnapshot().datasets.find((item) => item.id === aId)!.analysis?.customPeriod,
    ).toBe(2.3);
  } finally {
    store.dispose();
  }
});

test("diagnostic pixels require an existing in-bounds pixel frame", async () => {
  const obs = observation();
  obs.pixelFrames = null;
  const { store, dataset } = await setup(obs);
  try {
    store.actions.selectPixels([0], "replace");
    expect(dataset().activeLayerId).toBe(
      store.getLayerSnapshot(dataset().id).activeLayer?.id ?? null,
    );
    expect(store.getSnapshot().selectedPixels.size).toBe(0);
  } finally {
    store.dispose();
  }
});

test("a delayed dataset activation cannot select a removed dataset", async () => {
  const { store, dataset } = await setup();
  try {
    const removedId = dataset().id;
    await store.actions.addDataset(new File([], "B.fits"), null, new AbortController().signal);
    const remainingId = dataset().id;
    store.actions.removeDataset(removedId);
    store.actions.activateDataset(removedId);
    expect(store.getSnapshot().activeId).toBe(remainingId);
    expect(dataset().activeLayerId).toBe(
      store.getLayerSnapshot(remainingId).activeLayer?.id ?? null,
    );
  } finally {
    store.dispose();
  }
});

test("disposing while FITS is loading cannot resurrect datasets or computation stores", async () => {
  let loaded!: (value: FitsObservation) => void;
  const store = new StudioStore({
    loadObservation: () =>
      new Promise((resolve) => {
        loaded = resolve;
      }),
    createAnalysisStore: () => {
      throw new Error("Disposed stores must not create workers");
    },
  });
  const pending = store.actions.addDataset(
    new File([], "late.fits"),
    null,
    new AbortController().signal,
  );
  store.dispose();
  loaded(observation());
  await pending;
  expect(store.getSnapshot().datasets).toHaveLength(0);
});
