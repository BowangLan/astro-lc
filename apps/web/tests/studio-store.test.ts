import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import { LayerExtractionStore } from "../src/features/studio/state/layer-extraction-store";
import type { LayerExtractionWorker } from "../src/features/studio/state/layer-extraction-store";
import { defaultLayerConfig } from "../src/features/studio/model/light-curve-layer";
import { selectActiveDataset, StudioStore } from "../src/features/studio/state/studio-store";

function makeObservation(target: string, frameCount = 4): FitsObservation {
  const width = 3;
  const height = 3;
  const frameSize = width * height;
  const values = new Float64Array(frameCount * frameSize);
  const median = new Float64Array(frameSize);
  for (let px = 0; px < frameSize; px++) {
    const base = px === 4 ? 100 : 10;
    median[px] = base;
    for (let f = 0; f < frameCount; f++) {
      values[f * frameSize + px] = base + f;
    }
  }
  return {
    target,
    mission: "TESS",
    time: Float64Array.from({ length: frameCount }, (_, i) => 100 + i),
    timeLabel: "BTJD",
    series: [
      {
        name: "PDCSAP_FLUX",
        unit: "e-/s",
        flux: Float64Array.from({ length: frameCount }, (_, i) => 1000 + i),
      },
      {
        name: "SAP_FLUX",
        unit: "e-/s",
        flux: Float64Array.from({ length: frameCount }, (_, i) => 950 + i),
      },
    ],
    quality: null,
    aperture: null,
    pixelFrames: {
      width,
      height,
      unit: "e-/s",
      values,
      cadenceRows: Uint32Array.from({ length: frameCount }, (_, i) => i),
      median,
      min: 10,
      max: 110,
    },
  };
}

function makeFakeWorker() {
  let terminated = false;
  const posted: unknown[] = [];
  const worker: LayerExtractionWorker = {
    onmessage: null,
    onerror: null,
    onmessageerror: null,
    postMessage(message) {
      posted.push(message);
    },
    terminate() {
      terminated = true;
    },
  };
  return {
    worker,
    posted,
    isTerminated: () => terminated,
  };
}

test("StudioStore preserves per-dataset LayerExtractionStore across switches and cleans up on remove", async () => {
  const obsA = makeObservation("Target A");
  const obsB = makeObservation("Target B");
  const observations = new Map<string, FitsObservation>([
    ["a.fits", obsA],
    ["b.fits", obsB],
  ]);
  const workers: ReturnType<typeof makeFakeWorker>[] = [];
  const store = new StudioStore({
    createAnalysisStore: () =>
      new PeriodAnalysisStore(() => ({
        onmessage: null,
        onerror: null,
        postMessage() {},
        terminate() {},
      })),
    loadObservation: async (file) => observations.get(file.name) ?? null,
    createExtractionStore: (observation) =>
      new LayerExtractionStore(observation, () => {
        const fake = makeFakeWorker();
        workers.push(fake);
        return fake.worker;
      }),
  });

  try {
    const controller = new AbortController();
    await store.actions.addDataset(new File([], "a.fits"), null, controller.signal, "hist:a");
    const firstId = store.getSnapshot().activeId!;
    const storeA = store.getExtractionStore(firstId);
    expect(storeA).not.toBeNull();

    // Add a layer so worker A initializes.
    store.actions.createLayer("SAP 1", defaultLayerConfig("sap", obsA, [4]));
    expect(workers).toHaveLength(1);
    expect(workers[0].isTerminated()).toBe(false);

    // Load Dataset B and switch back and forth: Dataset A's extraction store stays alive.
    await store.actions.addDataset(new File([], "b.fits"), null, controller.signal, "hist:b");
    const secondId = store.getSnapshot().activeId!;
    expect(secondId).not.toBe(firstId);
    expect(store.getExtractionStore(firstId)).toBe(storeA);
    expect(workers[0].isTerminated()).toBe(false);

    // Loading duplicate historyId activates existing Dataset A without adding a third dataset.
    await store.actions.addDataset(new File([], "a.fits"), null, controller.signal, "hist:a");
    expect(store.getSnapshot().datasets).toHaveLength(2);
    expect(store.getSnapshot().activeId).toBe(firstId);
    expect(store.getExtractionStore(firstId)).toBe(storeA);

    // Removing Dataset A terminates its worker and selects Dataset B.
    store.actions.removeDataset(firstId);
    expect(workers[0].isTerminated()).toBe(true);
    expect(store.getExtractionStore(firstId)).toBeNull();
    expect(store.getSnapshot().activeId).toBe(secondId);
  } finally {
    store.dispose();
  }
});

test("StudioStore playback updates cadenceIndex without changing unrelated slice references", async () => {
  const obs = makeObservation("Playback Target", 3);
  const store = new StudioStore({
    createAnalysisStore: () =>
      new PeriodAnalysisStore(() => ({
        onmessage: null,
        onerror: null,
        postMessage() {},
        terminate() {},
      })),
    loadObservation: async () => obs,
    createExtractionStore: (observation) =>
      new LayerExtractionStore(observation, () => makeFakeWorker().worker),
  });

  try {
    await store.actions.addDataset(new File([], "p.fits"), null, new AbortController().signal);
    store.actions.setPlaybackFps(100);

    const before = store.getSnapshot();
    store.actions.togglePlayback();
    expect(store.getSnapshot().isPlaying).toBe(true);
    expect(store.getSnapshot().cadenceIndex).toBe(0);

    await new Promise((resolve) => setTimeout(resolve, 35));
    const after = store.getSnapshot();
    expect(after.cadenceIndex).not.toBe(before.cadenceIndex);
    // Unrelated slices stay referentially identical so non-playback selectors bail out.
    expect(after.datasets).toBe(before.datasets);
    expect(after.selectedPixels).toBe(before.selectedPixels);
    expect(after.aperturePreview).toBe(before.aperturePreview);
    expect(after.layerDialog).toBe(before.layerDialog);

    store.actions.selectCadence(2);
    expect(store.getSnapshot().isPlaying).toBe(false);
    expect(store.getSnapshot().cadenceIndex).toBe(2);
  } finally {
    store.dispose();
  }
});

test("StudioStore manages aperture builder, saved apertures, layers, and pixel selection atomically", async () => {
  const obs = makeObservation("Builder Target", 4);
  const store = new StudioStore({
    createAnalysisStore: () =>
      new PeriodAnalysisStore(() => ({
        onmessage: null,
        onerror: null,
        postMessage() {},
        terminate() {},
      })),
    loadObservation: async () => obs,
    createExtractionStore: (observation) =>
      new LayerExtractionStore(observation, () => makeFakeWorker().worker),
  });

  try {
    await store.actions.addDataset(new File([], "b.fits"), null, new AbortController().signal);
    store.actions.selectCadence(2);

    // Open builder saves previousCadence, resets live cadence to null, and populates preview.
    store.actions.openApertureBuilder(null);
    expect(store.getSnapshot().cadenceIndex).toBeNull();
    expect(store.getSnapshot().apertureBuilder?.previousCadence).toBe(2);
    expect(store.getSnapshot().aperturePreview?.length).toBeGreaterThan(0);
    expect(store.getSnapshot().previewConfig?.method).toBe("sap");

    // Cancel restores previous cadence and clears preview.
    store.actions.cancelApertureBuilder();
    expect(store.getSnapshot().cadenceIndex).toBe(2);
    expect(store.getSnapshot().apertureBuilder).toBeNull();
    expect(store.getSnapshot().aperturePreview).toBeNull();
    expect(store.getSnapshot().previewConfig).toBeNull();

    // Save with createLayer opens layerDialog with initialAperture in one transition.
    store.actions.openApertureBuilder(null);
    store.actions.saveAperture(
      {
        name: "Core",
        pixels: [4, 5],
        origin: { kind: "manual" },
      },
      { createLayer: true },
    );
    const datasetAfterSave = selectActiveDataset(store.getSnapshot())!;
    expect(datasetAfterSave.apertures).toHaveLength(1);
    expect(datasetAfterSave.apertures?.[0].name).toBe("Core");
    expect(store.getSnapshot().cadenceIndex).toBe(2);
    expect(store.getSnapshot().layerDialog.open).toBe(true);
    expect(store.getSnapshot().layerDialog.initialAperture?.name).toBe("Core");

    // Layer creation, rename, isolate, outlier toggle, and removal.
    store.actions.createLayer("SAP Core", defaultLayerConfig("sap", obs, [4, 5]), "Core");
    store.actions.renameLayer(1, "SAP Renamed");
    store.actions.toggleOutliers("aperture:1");
    store.actions.isolateLayer(1);

    let active = selectActiveDataset(store.getSnapshot())!;
    expect(active.layers?.[0].name).toBe("SAP Renamed");
    expect(active.outlierLayers?.has("aperture:1")).toBe(true);
    expect(active.hiddenLayers.has("source:PDCSAP_FLUX")).toBe(true);
    expect(active.hiddenLayers.has("aperture:1")).toBe(false);

    // Selecting pixels unhides newly selected pixel layers.
    store.actions.toggleLayer("pixel:4");
    expect(selectActiveDataset(store.getSnapshot())!.hiddenLayers.has("pixel:4")).toBe(true);
    store.actions.selectPixels([4], "single");
    expect(store.getSnapshot().selectedPixels.has(4)).toBe(true);
    expect(selectActiveDataset(store.getSnapshot())!.hiddenLayers.has("pixel:4")).toBe(false);

    store.actions.removeLayer(1);
    active = selectActiveDataset(store.getSnapshot())!;
    expect(active.layers).toHaveLength(0);
    expect(active.outlierLayers?.has("aperture:1")).toBe(false);
  } finally {
    store.dispose();
  }
});
