import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import {
  defaultLayerConfig,
  layerConfigCacheKey,
} from "../src/features/studio/model/light-curve-layer";
import type {
  LayerSnapshotInputs,
  LayerExtractionResult,
} from "../src/features/studio/model/layer-snapshot";
import { LayerSnapshotCache } from "../src/features/studio/state/layer-snapshot-cache";
import {
  layerChartSeries,
  layerHistogram,
  layerApertureLabel,
  layerDistributionStatus,
} from "../src/features/studio/model/layer-chart-data";
import { foldLightCurve } from "../src/lib/lightcurve/fold/fold-lightcurve";

function observation(): FitsObservation {
  const time = Float64Array.from({ length: 120 }, (_, i) => i * 0.1);
  return {
    target: "Snapshot",
    time,
    timeLabel: "days",
    timeUnit: "d",
    series: [
      { name: "FLUX", unit: "e-/s", flux: Float64Array.from(time, (t) => 10 + Math.sin(t)) },
    ],
    quality: { name: "QUALITY", flags: Float64Array.from(time, (_, i) => (i === 5 ? 1 : 0)) },
    aperture: { kind: "threshold", pixelCount: 24 },
    pixelFrames: {
      width: 2,
      height: 1,
      unit: "e-/s",
      values: Float64Array.from({ length: 240 }, (_, i) => i),
      cadenceRows: Uint32Array.from(time, (_, i) => i),
      median: Float64Array.of(1, 2),
      min: 0,
      max: 240,
    },
  };
}
function inputs(changes: Partial<LayerSnapshotInputs> = {}): LayerSnapshotInputs {
  return {
    layers: [],
    selectedPixels: new Map(),
    hiddenLayers: new Set(),
    hideFlagged: false,
    activeLayerId: "source:FLUX",
    previewConfig: null,
    ...changes,
  };
}
function ready(cache: LayerSnapshotCache) {
  const layer = cache.getSnapshot().activeLayer!;
  if (layer.data.status !== "ready") throw new Error("Expected ready layer");
  return { layer, data: layer.data, curve: layer.data.processed.curve };
}

for (const origin of ["source", "pixel", "custom"] as const)
  for (const unit of ["relative", null]) {
    test(`${origin} aperture override shares returned unit ${unit}, mask and processed samples across consumers`, () => {
      const obs = observation();
      const config = defaultLayerConfig("sap", obs, [1]);
      const id =
        origin === "custom" ? "aperture:1" : origin === "pixel" ? "pixel:0" : "source:FLUX";
      const cache = new LayerSnapshotCache(obs);
      const flux = Float64Array.from(obs.time, (t) => 10 + 0.01 * Math.sin(t));
      flux[40] = 1000;
      const fluxError = new Float64Array(flux.length).fill(0.1);
      fluxError[6] = NaN;
      cache.update(
        inputs({
          activeLayerId: id,
          hideFlagged: true,
          outlierLayers: new Set([id]),
          selectedPixels: new Map([[0, "red"]]),
          layers:
            origin === "custom"
              ? [{ id: 1, name: "Custom", config, apertureLabel: "New mask" }]
              : [],
          overrides:
            origin !== "custom"
              ? new Map([[id, { config, apertureLabel: "New mask" }]])
              : undefined,
        }),
        new Map([
          [
            layerConfigCacheKey(config),
            { status: "ready", flux, fluxError, aperturePixels: [1], curve: { fluxUnit: unit } },
          ],
        ]),
      );
      const { layer, curve } = ready(cache);
      const chart = layerChartSeries(layer, false)!;
      const histogram = layerHistogram(layer);
      const analysis = cache.getAnalysisInput().curve!;
      const folded = foldLightCurve(analysis, 2);
      expect(layer.origin).toBe(origin);
      expect(layer.unit).toBe(unit);
      expect(curve.fluxUnit).toBe(unit);
      expect(analysis.fluxUnit).toBe(unit);
      expect(layer.pixelDisplayMask).toEqual([1]);
      expect(layer.aperture?.pixels).toEqual([1]);
      expect(layer.aperture?.pixelCount).toBe(1);
      expect(layerApertureLabel(layer)).toBe(`${layer.label} · New mask · 1 pixel`);
      expect(chart.points).toBe(layer.data.status === "ready" ? layer.data.processed.points : null);
      expect(chart.points.map((point) => point.index)).toEqual([...analysis.sourceIndices]);
      expect(analysis.sourceIndices).toBe(curve.sourceIndices);
      expect(analysis.flux).toBe(curve.flux);
      expect(histogram.count).toBe(chart.points.length);
      expect(histogram.bins.reduce((count, bin) => count + bin.count, 0)).toBe(chart.points.length);
      expect([...folded.sourceIndices].sort((a, b) => a - b)).toEqual([...analysis.sourceIndices]);
      expect([...curve.sourceIndices]).not.toContain(5);
      expect([...curve.sourceIndices]).not.toContain(40);
      expect(Number.isNaN(curve.fluxError![curve.sourceIndices.indexOf(6)])).toBe(true);
      const before = curve.flux.slice();
      layerChartSeries(layer, true);
      expect(curve.flux).toEqual(before);
    });
  }

test("processed data survives focus A→B→A, rename, visibility and unrelated extraction", () => {
  const obs = observation();
  const cache = new LayerSnapshotCache(obs);
  const config = defaultLayerConfig("sap", obs, [0]);
  const base = inputs({
    layers: [{ id: 1, name: "A", config }],
    selectedPixels: new Map([
      [0, "red"],
      [1, "blue"],
    ]),
  });
  const extracted = new Map<string, LayerExtractionResult>([
    [
      layerConfigCacheKey(config),
      { status: "ready", flux: obs.series[0].flux, aperturePixels: [0] },
    ],
  ]);
  cache.update({ ...base, activeLayerId: "aperture:1" }, extracted);
  const a = ready(cache);
  const aInput = cache.getAnalysisInput();
  cache.update({ ...base, activeLayerId: "pixel:0" }, extracted);
  const pixel = ready(cache);
  cache.update(
    { ...base, activeLayerId: "pixel:0", selectedPixels: new Map([[0, "red"]]) },
    extracted,
  );
  expect(ready(cache).data).toBe(pixel.data);
  cache.update(
    {
      ...base,
      layers: [{ id: 1, name: "Renamed", config }],
      hiddenLayers: new Set(["source:FLUX"]),
      activeLayerId: "aperture:1",
    },
    extracted,
  );
  const after = ready(cache);
  expect(after.layer.label).toBe("Renamed · SAP");
  expect(after.data).toBe(a.data);
  expect(after.curve).toBe(a.curve);
  expect(cache.getAnalysisInput()).toBe(aInput);
  const other = defaultLayerConfig("sap", obs, [1]);
  cache.update(
    {
      ...base,
      activeLayerId: "aperture:1",
      layers: [...base.layers, { id: 2, name: "Other", config: other }],
    },
    new Map([
      ...extracted,
      [layerConfigCacheKey(other), { status: "ready", flux: new Float64Array(120) }],
    ]),
  );
  expect(ready(cache).data).toBe(a.data);
});

test("empty masks, unknown masks and SFF series masks remain distinct", () => {
  const obs = observation();
  const cache = new LayerSnapshotCache(obs);
  cache.update(inputs(), new Map());
  expect(ready(cache).layer.aperture).toEqual({
    kind: "threshold",
    label: null,
    pixels: null,
    pixelCount: 24,
  });
  expect(ready(cache).layer.pixelDisplayMask).toBeNull();
  expect(ready(cache).layer.method).toBeNull();
  const config = defaultLayerConfig("sap", obs, [1]);
  const base = inputs({ activeLayerId: "aperture:1", layers: [{ id: 1, name: "Mask", config }] });
  cache.update(base, new Map());
  expect(cache.getSnapshot().activeLayer!.pixelDisplayMask).toEqual([1]);
  cache.update(
    base,
    new Map([
      [
        layerConfigCacheKey(config),
        { status: "ready", flux: obs.series[0].flux, aperturePixels: [] },
      ],
    ]),
  );
  expect(ready(cache).layer.pixelDisplayMask).toEqual([]);
  expect(ready(cache).layer.aperture?.pixelCount).toBe(0);
  const sff = defaultLayerConfig("sff", { ...obs, pixelFrames: null });
  cache.update(
    inputs({ activeLayerId: "aperture:2", layers: [{ id: 2, name: "Series", config: sff }] }),
    new Map(),
  );
  expect(cache.getSnapshot().activeLayer!.aperture).toBeNull();
  expect(cache.getSnapshot().activeLayer!.pixelDisplayMask).toBeNull();
});

test("finite time and quality are filtered before clipping; time conversion errors remain analysis-only", () => {
  const obs = observation();
  obs.time[40] = NaN;
  obs.series[0].flux[40] = 1000;
  obs.timeUnit = "s";
  const cache = new LayerSnapshotCache(obs);
  cache.update(inputs({ hideFlagged: true, outlierLayers: new Set(["source:FLUX"]) }), new Map());
  const { curve } = ready(cache);
  const analysis = cache.getAnalysisInput().curve!;
  expect([...curve.sourceIndices]).not.toContain(40);
  expect([...curve.sourceIndices]).not.toContain(5);
  expect(analysis.time[1]).toBe(curve.time[1] / 86400);
  expect(analysis.sourceIndices).toBe(curve.sourceIndices);
  expect(analysis.flux).toBe(curve.flux);
  const unknown = new LayerSnapshotCache({ ...obs, timeUnit: "unknown" });
  unknown.update(inputs(), new Map());
  expect(ready(unknown).curve.time[1]).toBe(obs.time[1]);
  expect(unknown.getAnalysisInput().error).toContain("recognized");
  expect(layerHistogram(unknown.getSnapshot().activeLayer).count).toBe(119);
});

test("ready-empty is distinct from pending/unavailable and cannot expose previous arrays", () => {
  const obs = observation();
  const cache = new LayerSnapshotCache(obs);
  const a = defaultLayerConfig("sap", obs, [0]);
  const b = defaultLayerConfig("sap", obs, [1]);
  const update = (config: typeof a, extracted: ReadonlyMap<string, LayerExtractionResult>) =>
    cache.update(
      inputs({ activeLayerId: "aperture:1", layers: [{ id: 1, name: "A", config }] }),
      extracted,
    );
  update(
    a,
    new Map([
      [layerConfigCacheKey(a), { status: "ready", flux: obs.series[0].flux, aperturePixels: [0] }],
    ]),
  );
  ready(cache);
  expect(layerDistributionStatus(cache.getSnapshot().activeLayer)).toBeNull();
  expect(layerDistributionStatus(null)).toContain("Show a light curve layer");
  update(b, new Map());
  expect(cache.getSnapshot().activeLayer!.data).toEqual({ status: "pending" });
  expect(layerDistributionStatus(cache.getSnapshot().activeLayer)).toContain("Waiting");
  expect(cache.getSnapshot().activeLayer!.pixelDisplayMask).toEqual([1]);
  expect(layerChartSeries(cache.getSnapshot().activeLayer!, false)).toBeNull();
  expect(layerHistogram(cache.getSnapshot().activeLayer).count).toBe(0);
  expect(cache.getAnalysisInput().curve).toBeNull();
  update(b, new Map([[layerConfigCacheKey(b), { status: "unavailable", message: "Failed" }]]));
  expect(cache.getSnapshot().activeLayer!.data).toEqual({
    status: "unavailable",
    message: "Failed",
  });
  update(
    b,
    new Map([[layerConfigCacheKey(b), { status: "ready", flux: new Float64Array(120).fill(NaN) }]]),
  );
  expect(layerDistributionStatus(cache.getSnapshot().activeLayer)).toContain("No retained");
  expect(ready(cache).curve.flux.length).toBe(0);
  expect(layerHistogram(cache.getSnapshot().activeLayer).count).toBe(0);
});
