import { expect, test } from "bun:test";
import { openFits } from "../src/features/studio/model/fits-file";
import { extractObservation } from "../src/features/studio/model/fits";
import { defaultPeriodAnalysis } from "../src/features/studio/model/period-analysis";
import {
  piMensaeTutorialSettings,
  foldedFluxDraft,
  parseFoldedFluxSettings,
} from "../src/features/studio/model/folded-flux-settings";
import { StudioStore, selectActiveDataset } from "../src/features/studio/state/studio-store";
import { PeriodAnalysisStore } from "../src/features/studio/state/period-analysis-store";
import type {
  PeriodAnalysisRequest,
  PeriodAnalysisResponse,
} from "../src/features/studio/workers/period-analysis-protocol";
import type { FoldedFluxRequest } from "../src/features/studio/computation/folded-flux-computation";
import type { FoldedFluxResponse } from "../src/features/studio/workers/folded-flux.worker";

// Independent reference generated with native Lightkurve from the full, archived
// Sector 1 SPOC product. Source URL, file SHA256, and versions are in the fixture.
test("real Pi Mensae Sector 1 tutorial matches native Lightkurve through FITS, worker computation, folding, and binning", async () => {
  const reference = await Bun.file(
    new URL("./fixtures/pi-mensae-sector1-reference.json", import.meta.url),
  ).json();
  const observation = extractObservation(
    await openFits(Bun.file(new URL("./fixtures/pi-mensae-sector1-lc.fits.gz", import.meta.url))),
  )!;
  expect(observation.metadata?.sector).toBe(1);
  const source = observation.series.find((series) => /PDC/i.test(series.name))!;
  expect(source).toBeDefined();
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
  const periodWorker = new Worker(
    new URL("../src/features/studio/workers/period-analysis.worker.ts", import.meta.url),
  );
  const foldWorker = new Worker(
    new URL("../src/features/studio/workers/folded-flux.worker.ts", import.meta.url),
  );
  try {
    await store.actions.addDataset(
      new File([], "pi-mensae.fits"),
      null,
      new AbortController().signal,
    );
    store.actions.activateLayer(`source:${source.name}`);
    store.actions.toggleOutliers(`source:${source.name}`);
    store.actions.configureAnalysis({ hideFlagged: true, customPeriod: 6.27 });
    // Reproduce the user's starting state, then exercise the same preset action as the UI.
    store.actions.configureFoldedAnalysis(
      piMensaeTutorialSettings(selectActiveDataset(store.getSnapshot())!.analysis!),
    );
    const dataset = selectActiveDataset(store.getSnapshot())!;
    const settings = dataset.analysis!;
    expect(settings.customPeriod).toBe(6.27);
    expect(settings.customEpoch).toBe(1325.504);
    expect(dataset.outlierLayers?.has(`source:${source.name}`)).toBe(false);
    const input = store.getAnalysisInput(dataset.id).curve!;
    expect(input.time.length).toBe(reference.expected.inputCount);
    const response = await new Promise<PeriodAnalysisResponse>((resolve, reject) => {
      periodWorker.onmessage = ({ data }) => resolve(data);
      periodWorker.onerror = (event) => reject(new Error(event.message));
      periodWorker.postMessage({
        id: 1,
        input,
        options: settings.search,
      } satisfies PeriodAnalysisRequest);
    });
    if ("error" in response) throw new Error(response.error);
    const { result } = response;
    expect(result.curve.time.length).toBe(reference.expected.retainedCount);
    const foldResponse = await new Promise<FoldedFluxResponse>((resolve, reject) => {
      foldWorker.onmessage = ({ data }) => resolve(data);
      foldWorker.onerror = (event) => reject(new Error(event.message));
      foldWorker.postMessage({
        input: result.curve,
        period: settings.customPeriod!,
        epoch: settings.customEpoch!,
        binMinutes: settings.binMinutes!,
      } satisfies FoldedFluxRequest);
    });
    if ("error" in foldResponse) throw new Error(foldResponse.error);
    const binned = foldResponse.result.binned!;
    expect(binned.time.length).toBe(1806);
    expect(binned.counts.reduce((sum, count) => sum + count, 0)).toBe(16169);
    for (let i = 0; i < binned.time.length; i++) {
      expect(Math.abs(binned.time[i] - reference.expected.time[i])).toBeLessThan(1e-12);
      expect(Math.abs(binned.flux[i] - reference.expected.flux[i])).toBeLessThan(5e-8);
      expect(Math.abs(binned.fluxError[i] - reference.expected.fluxError[i])).toBeLessThan(3e-12);
    }
    const minimum = Math.min(...binned.flux);
    const phase = binned.time[binned.flux.indexOf(minimum)];
    expect(Math.abs(phase)).toBeLessThan(0.06);
    expect(minimum).toBeLessThan(0.9997);
    expect(minimum).toBeGreaterThan(0.9996);
  } finally {
    periodWorker.terminate();
    foldWorker.terminate();
    store.dispose();
  }
}, 30_000);

test("fold settings round-trip the tutorial and reject invalid processing inputs", () => {
  const settings = piMensaeTutorialSettings(defaultPeriodAnalysis);
  expect(parseFoldedFluxSettings(foldedFluxDraft(settings), settings)).toEqual(settings);
  const displayEdit = parseFoldedFluxSettings(
    { ...foldedFluxDraft(settings), epoch: "1326", binMinutes: "10" },
    settings,
  );
  expect(displayEdit.search).toBe(settings.search);
  expect(
    parseFoldedFluxSettings(foldedFluxDraft(defaultPeriodAnalysis), defaultPeriodAnalysis).search,
  ).toBe(defaultPeriodAnalysis.search);
  for (const patch of [
    { epoch: "NaN" },
    { binMinutes: "0" },
    { outlierSigma: "-1" },
    { windowLength: "1000" },
    { qualityBitmask: "-1" },
    { excludeTimeRanges: "1350,1346" },
    { excludeTimeRanges: "1," },
  ]) {
    expect(() =>
      parseFoldedFluxSettings({ ...foldedFluxDraft(settings), ...patch }, settings),
    ).toThrow();
  }
});
