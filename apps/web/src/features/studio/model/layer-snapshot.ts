import type { LightCurveData } from "@/lib/lightcurve/light-curve-data";
import type { FitsObservation } from "./fits";
import { apertureColor, fluxColor } from "./layer-colors";
import { layerConfigCacheKey, methodShortLabel } from "./light-curve-layer";
import type {
  ActiveLayerConfig,
  LayerExtractionOverride,
  LightCurveLayer,
  LightCurveMethod,
  MaskPreset,
} from "./light-curve-layer";
import { readLayerCadences } from "./layer-cadences";
import type { Cadence } from "./layer-cadences";
import { observationTimeMetadata } from "./studio-curve-adapter";
import type { PixelSelection } from "./pixel-selection";

/** Native observation time; only the period adapter may interpret this as days. */
export interface NativeLayerCurve extends LightCurveData {
  flux: Float64Array;
  fluxError?: Float64Array;
}

export interface LayerAperture {
  kind: MaskPreset | "full stamp" | "pixel";
  label: string | null;
  /** null means unknown; [] is a known empty aperture. */
  pixels: readonly number[] | null;
  pixelCount: number | null;
}

export interface RawLayerFlux {
  flux: Float64Array;
  fluxError?: Float64Array;
}

export type LayerSnapshotData =
  | { status: "pending" }
  | { status: "unavailable"; message: string }
  | {
      status: "ready";
      raw: RawLayerFlux;
      processed: { curve: NativeLayerCurve; points: Cadence[] };
    };

/** The single derived contract consumed by every committed-layer view. */
export interface LayerSnapshot {
  id: string;
  origin: "source" | "pixel" | "custom" | "preview";
  name: string;
  label: string;
  color: string;
  line: boolean;
  customLayerId: number | null;
  pixelIndex: number | null;
  method: LightCurveMethod | null;
  config: ActiveLayerConfig | null;
  extractionKey: string | null;
  aperture: LayerAperture | null;
  /** Resolved inspection policy; consumers pass this through without inferring it. */
  pixelDisplayMask: readonly number[] | null;
  unit: string | null;
  warnings: readonly string[];
  removeOutliers: boolean;
  visible: boolean;
  data: LayerSnapshotData;
}

/** Minimal worker-result contract; model code does not depend on worker/store modules. */
export type LayerExtractionResult =
  | { status: "pending" }
  | { status: "unavailable"; message: string }
  | ({
      status: "ready";
      curve?: { fluxUnit?: string | null };
      aperturePixels?: readonly number[];
      warnings?: readonly string[];
    } & RawLayerFlux);

export interface LayerSnapshotInputs {
  layers: readonly LightCurveLayer[];
  overrides?: ReadonlyMap<string, LayerExtractionOverride>;
  selectedPixels: PixelSelection;
  hiddenLayers: ReadonlySet<string>;
  outlierLayers?: ReadonlySet<string>;
  hideFlagged: boolean;
  qualityBitmask?: number;
  activeLayerId: string | null;
  previewConfig: ActiveLayerConfig | null;
}

export interface ResolvedLayerDefinition extends Omit<LayerSnapshot, "data"> {
  result: LayerExtractionResult;
}

const noWarnings: readonly string[] = [];
const pending: LayerExtractionResult = { status: "pending" };

/** All origin, extraction, unit, status and aperture precedence is resolved here. */
export function resolveLayerDefinitions(
  observation: FitsObservation,
  inputs: LayerSnapshotInputs,
  extracted: ReadonlyMap<string, LayerExtractionResult>,
  pixelFlux: (index: number) => RawLayerFlux,
): ResolvedLayerDefinition[] {
  function definition(
    base: Pick<
      ResolvedLayerDefinition,
      "id" | "origin" | "name" | "color" | "line" | "customLayerId" | "pixelIndex"
    >,
    unit: string | null,
    original: LayerExtractionResult,
    originalAperture: LayerAperture | null,
    config: ActiveLayerConfig | null,
    apertureLabel?: string,
    method: LightCurveMethod | null = null,
  ): ResolvedLayerDefinition {
    const extractionKey = config ? layerConfigCacheKey(config) : null;
    const result = extractionKey ? (extracted.get(extractionKey) ?? pending) : original;
    const pixelInput = config && !(config.method === "sff" && config.inputSource === "series");
    const pixels = pixelInput
      ? result.status === "ready" && result.aperturePixels !== undefined
        ? result.aperturePixels
        : config.apertureMask === "custom"
          ? (config.customPixels ?? null)
          : null
      : null;
    const aperture: LayerAperture | null = config
      ? pixelInput
        ? {
            kind: config.apertureMask === "all" ? "full stamp" : config.apertureMask,
            label: apertureLabel ?? null,
            pixels,
            pixelCount: pixels?.length ?? null,
          }
        : null
      : originalAperture;
    const resolvedMethod = config?.method ?? method;
    return {
      ...base,
      label:
        base.origin === "custom"
          ? `${base.name} · ${methodShortLabel(resolvedMethod!)}`
          : base.name,
      config,
      extractionKey,
      method: resolvedMethod,
      aperture,
      pixelDisplayMask: config ? (aperture?.pixels ?? null) : null,
      unit:
        result.status === "ready" && result.curve?.fluxUnit !== undefined
          ? result.curve.fluxUnit
          : unit,
      warnings: result.status === "ready" ? (result.warnings ?? noWarnings) : noWarnings,
      visible: base.origin === "preview" || !inputs.hiddenLayers.has(base.id),
      removeOutliers: base.origin !== "preview" && (inputs.outlierLayers?.has(base.id) ?? false),
      result,
    };
  }
  const definitions: ResolvedLayerDefinition[] = observation.series.map((series, index) => {
    const id = `source:${series.name}`;
    const override = inputs.overrides?.get(id);
    return definition(
      {
        id,
        origin: "source",
        name: series.name,
        color: fluxColor(series.name, index),
        line: series.name === "PDCSAP_FLUX" || series.name === "SAP_FLUX",
        customLayerId: null,
        pixelIndex: null,
      },
      series.unit,
      series.processing?.status === "unavailable"
        ? {
            status: "unavailable",
            message: series.processing.message ?? "Layer extraction is unavailable.",
          }
        : {
            status: "ready",
            flux: series.flux,
            fluxError: series.fluxError,
            warnings: series.processing?.message ? [series.processing.message] : noWarnings,
          },
      observation.aperture
        ? { ...observation.aperture, pixels: observation.aperture.pixels ?? null, label: null }
        : null,
      override?.config ?? null,
      override?.apertureLabel,
      series.processing?.method ?? null,
    );
  });
  const frames = observation.pixelFrames;
  if (frames)
    for (const [index, color] of inputs.selectedPixels) {
      const id = `pixel:${index}`;
      const override = inputs.overrides?.get(id);
      definitions.push(
        definition(
          {
            id,
            origin: "pixel",
            name: `Pixel (${(index % frames.width) + 1}, ${Math.floor(index / frames.width) + 1})`,
            color,
            line: true,
            customLayerId: null,
            pixelIndex: index,
          },
          frames.unit,
          { status: "ready", ...pixelFlux(index) },
          { kind: "pixel", label: null, pixels: [index], pixelCount: 1 },
          override?.config ?? null,
          override?.apertureLabel,
        ),
      );
    }
  for (const layer of inputs.layers) {
    const config = layer.config;
    const seriesName = config.method === "sff" ? config.seriesName : undefined;
    const unit =
      config.method === "sff" && config.inputSource === "series"
        ? (observation.series.find((series) => series.name === seriesName)?.unit ?? null)
        : (observation.pixelFrames?.unit ?? observation.series[0]?.unit ?? null);
    definitions.push(
      definition(
        {
          id: `aperture:${layer.id}`,
          origin: "custom",
          name: layer.name,
          color: apertureColor(layer.id),
          line: false,
          customLayerId: layer.id,
          pixelIndex: null,
        },
        unit,
        pending,
        null,
        layer.config,
        layer.apertureLabel,
      ),
    );
  }
  if (inputs.previewConfig)
    definitions.push(
      definition(
        {
          id: "preview",
          origin: "preview",
          name: "Aperture Preview (SAP)",
          color: "var(--color-sky-400)",
          line: false,
          customLayerId: null,
          pixelIndex: null,
        },
        frames?.unit ?? null,
        pending,
        null,
        inputs.previewConfig,
      ),
    );
  return definitions;
}

/** One cadence-selection/clipping pass produces both scientific arrays and chart points. */
export function processLayerFlux(
  observation: FitsObservation,
  raw: RawLayerFlux,
  hideFlagged: boolean,
  removeOutliers: boolean,
  qualityBitmask?: number,
): Extract<LayerSnapshotData, { status: "ready" }> {
  const points = readLayerCadences(
    observation.time,
    (index) => raw.flux[index],
    hideFlagged ? observation.quality?.flags : undefined,
    removeOutliers,
    qualityBitmask,
  );
  const curve: NativeLayerCurve = {
    time: Float64Array.from(points, (point) => point.time),
    flux: Float64Array.from(points, (point) => point.flux),
    fluxError: raw.fluxError
      ? Float64Array.from(points, (point) => raw.fluxError![point.index])
      : undefined,
    sourceIndices: Uint32Array.from(points, (point) => point.index),
    timeMetadata: observationTimeMetadata(observation),
  };
  return { status: "ready", raw, processed: { curve, points } };
}
