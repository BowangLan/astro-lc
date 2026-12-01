import { expect, test } from "bun:test";
import { createTypeScriptAstroEngine } from "../src/lib/astro/engine/typescript-astro-engine";
import type { AstroImplementation } from "../src/lib/astro/engine/astro-engine-types";
import type { LightCurveData } from "../src/lib/lightcurve/light-curve-data";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { computeLayerCurve } from "../src/features/studio/computation/layer-computation";
import {
  defaultLayerConfig,
  layerConfigCacheKey,
} from "../src/features/studio/model/light-curve-layer";
import { alignCurveToObservation } from "../src/features/studio/model/studio-curve-adapter";
import { LayerSnapshotCache } from "../src/features/studio/state/layer-snapshot-cache";

function observation(): FitsObservation {
  return {
    target: "Engine boundary",
    time: Float64Array.of(10, 11, 12, 13, 14),
    timeLabel: "days",
    timeUnit: "d",
    series: [],
    quality: { name: "QUALITY", flags: Float64Array.of(0, 1, 0, 0, 0) },
    aperture: null,
    pixelFrames: {
      width: 1,
      height: 1,
      unit: "e-/s",
      values: Float32Array.of(1, 2, 3, 4, 5),
      cadenceRows: Uint32Array.of(4, 3, 2, 1, 0),
      median: Float64Array.of(3),
      min: 1,
      max: 5,
    },
  };
}

function subsetCurve(): LightCurveData {
  return {
    time: Float64Array.of(13, 11),
    flux: Float32Array.of(7, 9),
    fluxError: Float32Array.of(0.25, 0.5),
    sourceIndices: Uint32Array.of(3, 1),
    timeMetadata: { unit: "d" },
    fluxUnit: "e-/s",
  };
}

const alternateSap: AstroImplementation = {
  id: "alternate-sap",
  version: "test-contract",
  operations: {
    "photometry.sap": () => ({
      curve: subsetCurve(),
      centroidCol: Float64Array.of(30, 10),
      centroidRow: Float64Array.of(31, 11),
      diagnostics: {
        method: "sap",
        reference: "test implementation, not a WASM runtime",
        resolvedMaskKind: "all",
        aperturePixels: [0],
        fluxMethod: "sum",
        centroidMethod: "moments",
        warnings: ["SAP warning"],
      },
    }),
  },
};

test("chart alignment uses observation cadence identities and preserves native scientific output", () => {
  const curve = subsetCurve();
  const aligned = alignCurveToObservation(curve, observation().time);
  expect(Array.from(aligned.flux)).toEqual([NaN, 9, NaN, 7, NaN]);
  expect(Array.from(aligned.fluxError!)).toEqual([NaN, 0.5, NaN, 0.25, NaN]);
  expect(curve.flux).toBeInstanceOf(Float32Array);
  expect(Array.from(curve.sourceIndices)).toEqual([3, 1]);
  expect(Array.from(curve.time)).toEqual([13, 11]);
});

test("chart alignment rejects ambiguous mappings instead of silently drawing incorrect samples", () => {
  const time = observation().time;
  expect(() =>
    alignCurveToObservation({ ...subsetCurve(), sourceIndices: Uint32Array.of(1, 1) }, time),
  ).toThrow();
  expect(() =>
    alignCurveToObservation({ ...subsetCurve(), sourceIndices: Uint32Array.of(3, 8) }, time),
  ).toThrow("source cadence");
  expect(() =>
    alignCurveToObservation({ ...subsetCurve(), time: Float64Array.of(13, 12) }, time),
  ).toThrow("timestamps");
  expect(() =>
    alignCurveToObservation({ ...subsetCurve(), fluxError: Float32Array.of(1) }, time),
  ).toThrow("matching lengths");
});

test("analysis preparation preserves derived flux units and declared day/reference metadata", () => {
  const input = observation();
  const config = defaultLayerConfig("sap", input, [0]);
  const curve = subsetCurve();
  const derivedCurve: LightCurveData = { ...curve, fluxUnit: "relative" };
  const extracted = new Map([
    [
      layerConfigCacheKey(config),
      {
        status: "ready" as const,
        ...alignCurveToObservation(curve, input.time),
        curve: derivedCurve,
      },
    ],
  ]);
  const layers = [{ id: 1, name: "Derived", config }];
  const cache = new LayerSnapshotCache(input);
  const update = () =>
    cache.update(
      {
        layers,
        selectedPixels: new Map(),
        hiddenLayers: new Set(),
        activeLayerId: "aperture:1",
        hideFlagged: false,
        previewConfig: null,
      },
      extracted,
    );
  update();
  const source = cache.getSnapshot().activeLayer!;
  expect(source.unit).toBe("relative");
  const prepared = cache.getAnalysisInput().curve!;
  expect(prepared.fluxUnit).toBe("relative");
  expect(prepared.timeMetadata).toEqual({
    unit: "d",
    referenceBjd: input.metadata?.bjdRef ?? null,
  });
  expect(Array.from(prepared.sourceIndices)).toEqual([1, 3]);
  extracted.get(layerConfigCacheKey(config))!.curve.fluxUnit = null;
  update();
  expect(cache.getSnapshot().activeLayer!.unit).toBeNull();
});

test("studio SAP dispatch honors a different implementation without changing layer settings", async () => {
  const input = observation();
  const engine = createTypeScriptAstroEngine([alternateSap], { "photometry.sap": alternateSap.id });
  try {
    const config = defaultLayerConfig("sap", input, [0]);
    const output = await computeLayerCurve(engine, input, config);
    expect(config.method).toBe("sap");
    expect(output.curve.flux).toBeInstanceOf(Float32Array);
    expect(output.execution).toEqual([
      {
        operation: "photometry.sap",
        implementationId: alternateSap.id,
        implementationVersion: alternateSap.version,
      },
    ]);
    expect(output.warnings).toEqual(["SAP warning"]);
    expect(Array.from(alignCurveToObservation(output.curve, input.time).flux)).toEqual([
      NaN,
      9,
      NaN,
      7,
      NaN,
    ]);
    expect(Array.from(input.pixelFrames!.values)).toEqual([1, 2, 3, 4, 5]);
  } finally {
    await engine.dispose();
  }
});

test("SAP to SFF composition aligns chronology, break indices, scalar precision, centroids and quality mask", async () => {
  let sffCalled = false;
  const alternateSff: AstroImplementation = {
    id: "alternate-sff",
    version: "test-contract",
    operations: {
      "correctors.sff": (request) => {
        sffCalled = true;
        expect(request.input.flux).toBeInstanceOf(Float32Array);
        expect(Array.from(request.input.time)).toEqual([11, 13]);
        expect(Array.from(request.input.centroidCol)).toEqual([10, 30]);
        expect(Array.from(request.sourceIndices!)).toEqual([1, 3]);
        expect(Array.from(request.options!.cadence_mask!)).toEqual([false, true]);
        expect(request.options!.breakindex).toEqual([1]);
        return {
          curve: {
            time: request.input.time,
            flux: request.input.flux,
            fluxError: request.input.fluxError ?? undefined,
            sourceIndices: request.sourceIndices!,
            timeMetadata: request.timeMetadata,
            fluxUnit: request.fluxUnit,
          },
          diagnostics: {
            method: "sff",
            reference: "test implementation",
            windows: 1,
            bins: 1,
            timescale: 1,
            degree: 1,
            windowPoints: [0],
            arclength: new Float64Array(2),
            retainedCadenceIndices: [0, 1],
            fitCadences: 1,
            excludedCadences: 1,
            iterations: 1,
            model: new Float64Array(2),
            splineModel: new Float64Array(2),
            sffModel: new Float64Array(2),
            fitMask: [true, false],
            warnings: ["SFF warning"],
          },
        };
      },
    },
  };
  const input = observation();
  const config = defaultLayerConfig("sff", input, [0]);
  if (config.method !== "sff") throw new Error("Expected SFF config.");
  const engine = createTypeScriptAstroEngine([alternateSap, alternateSff], {
    "photometry.sap": alternateSap.id,
    "correctors.sff": alternateSff.id,
  });
  try {
    const output = await computeLayerCurve(engine, input, {
      ...config,
      cadenceMask: "unflagged",
      breakindex: [2, 4],
    });
    expect(sffCalled).toBe(true);
    expect(output.execution.map((step) => step.implementationId)).toEqual([
      alternateSap.id,
      alternateSff.id,
    ]);
    expect(output.warnings).toEqual(["SAP warning", "SFF warning"]);
    expect(output.aperturePixels).toEqual([0]);
    expect(Array.from(alignCurveToObservation(output.curve, input.time).flux)).toEqual([
      NaN,
      9,
      NaN,
      7,
      NaN,
    ]);
  } finally {
    await engine.dispose();
  }
});
