import type { SapCentroidMethod, SapFluxMethod } from "@/lib/photometry/sap/sap-types";
import type { FitsObservation } from "./fits";

export type LightCurveMethod = "sap" | "pld" | "sff" | "cbv" | "prf";

export const LIGHT_CURVE_METHODS: readonly LightCurveMethod[] = ["sap", "pld", "sff", "cbv", "prf"];

export type CadenceMaskPolicy = "all" | "unflagged";

export type MaskPreset =
  | "default"
  | "pipeline"
  | "threshold"
  | "all"
  | "background"
  | "empty"
  | "custom";

export interface SapLayerConfig {
  method: "sap";
  apertureMask: MaskPreset;
  customPixels?: readonly number[];
  threshold: number;
  referencePixelMode: "center" | "all" | "custom";
  referencePixelCol: number;
  referencePixelRow: number;
  fluxMethod: SapFluxMethod;
  centroidMethod: SapCentroidMethod;
}

export interface PldLayerConfig {
  method: "pld";
  apertureMask: MaskPreset;
  customPixels?: readonly number[];
  pldOrder: number | null;
  pcaComponents: number | null;
  pldApertureMask: "auto" | MaskPreset;
  pldCustomPixels?: readonly number[];
  backgroundApertureMask: MaskPreset;
  backgroundCustomPixels?: readonly number[];
  splineNKnots: number | null;
  splineDegree: number;
  normalizeBackgroundPixels: boolean | null;
  restoreTrend: boolean;
  sparse: boolean;
  cadenceMask: CadenceMaskPolicy;
  sigma: number;
  niters: number;
  propagateErrors: boolean;
  randomSeed: number | null;
}

export interface SffLayerConfig {
  method: "sff";
  inputSource: "tpf" | "series";
  seriesName?: string;
  apertureMask: MaskPreset;
  customPixels?: readonly number[];
  fluxMethod: SapFluxMethod;
  centroidMethod: SapCentroidMethod;
  windows: number;
  bins: number;
  timescale: number;
  /** Boundaries in FitsObservation.time cadence order, before any extraction subset. */
  breakindex: readonly number[] | null;
  degree: number;
  restoreTrend: boolean;
  sparse: boolean;
  cadenceMask: CadenceMaskPolicy;
  sigma: number;
  niters: number;
  propagateErrors: boolean;
  randomSeed: number | null;
}

export interface CbvLayerConfig {
  method: "cbv";
}

export interface PrfLayerConfig {
  method: "prf";
}

export type ActiveLayerConfig = SapLayerConfig | PldLayerConfig | SffLayerConfig;
export type LightCurveLayerConfig = ActiveLayerConfig | CbvLayerConfig | PrfLayerConfig;

export interface LightCurveLayer {
  id: number;
  name: string;
  config: ActiveLayerConfig;
  /** Custom pixel selection associated with the layer, when known upfront. */
  pixels?: readonly number[];
  /** Snapshot label of the aperture used when creating this layer. */
  apertureLabel?: string;
}

export function methodShortLabel(method: LightCurveMethod): string {
  switch (method) {
    case "sap":
      return "SAP";
    case "pld":
      return "PLD";
    case "sff":
      return "SFF";
    case "cbv":
      return "CBV";
    case "prf":
      return "PRF";
  }
}

export function methodFullName(method: LightCurveMethod): string {
  switch (method) {
    case "sap":
      return "Simple Aperture Photometry";
    case "pld":
      return "Pixel Level Decorrelation";
    case "sff":
      return "Self Flat-Fielding";
    case "cbv":
      return "Cotrending Basis Vectors";
    case "prf":
      return "Point Response Function";
  }
}

export function methodDescription(method: LightCurveMethod): string {
  switch (method) {
    case "sap":
      return "Combines flux across an aperture mask and estimates centroids per cadence.";
    case "pld":
      return "Removes spacecraft motion systematics using pixel-level basis vectors and a B-spline trend.";
    case "sff":
      return "Corrects roll-correlated flux variations along centroid arclength in time windows.";
    case "cbv":
      return "Detrends instrumental systematics against mission Cotrending Basis Vectors.";
    case "prf":
      return "Fits calibrated Kepler Pixel Response Function models directly to pixel stamps.";
  }
}

export function canonicalPixels(pixels?: readonly number[]): number[] {
  if (!pixels?.length) return [];
  return [...new Set(pixels)].sort((a, b) => a - b);
}

export function defaultLayerConfig(
  method: "sap" | "pld" | "sff",
  observation: FitsObservation,
  selectedPixels?: readonly number[],
): ActiveLayerConfig {
  const custom = canonicalPixels(selectedPixels);
  const hasPipeline = Boolean(observation.pixelFrames?.pipelineMask?.some(Boolean));
  const hasPixels = observation.pixelFrames !== null;
  const centerCol = observation.pixelFrames ? observation.pixelFrames.width / 2 : 0;
  const centerRow = observation.pixelFrames ? observation.pixelFrames.height / 2 : 0;

  if (method === "sap") {
    return {
      method: "sap",
      apertureMask: custom.length ? "custom" : hasPipeline ? "default" : "threshold",
      customPixels: custom.length ? custom : undefined,
      threshold: 3,
      referencePixelMode: "center",
      referencePixelCol: centerCol,
      referencePixelRow: centerRow,
      fluxMethod: "sum",
      centroidMethod: "moments",
    };
  }

  if (method === "pld") {
    return {
      method: "pld",
      apertureMask: custom.length ? "custom" : "threshold",
      customPixels: custom.length ? custom : undefined,
      pldOrder: null,
      pcaComponents: null,
      pldApertureMask: "auto",
      backgroundApertureMask: "background",
      splineNKnots: null,
      splineDegree: 5,
      normalizeBackgroundPixels: null,
      restoreTrend: true,
      sparse: false,
      cadenceMask: "all",
      sigma: 5,
      niters: 5,
      propagateErrors: false,
      randomSeed: null,
    };
  }

  const defaultSeries = observation.series.find((s) => s.flux.some(Number.isFinite))?.name;
  return {
    method: "sff",
    inputSource: hasPixels ? "tpf" : "series",
    seriesName: defaultSeries,
    apertureMask: custom.length >= 2 ? "custom" : hasPipeline ? "default" : "threshold",
    customPixels: custom.length >= 2 ? custom : undefined,
    fluxMethod: "sum",
    centroidMethod: "moments",
    windows: 20,
    bins: 5,
    timescale: 1.5,
    breakindex: null,
    degree: 3,
    restoreTrend: false,
    sparse: false,
    cadenceMask: "all",
    sigma: 5,
    niters: 5,
    propagateErrors: false,
    randomSeed: null,
  };
}

export function sapPreviewConfig(pixels: readonly number[]): SapLayerConfig {
  return {
    method: "sap",
    apertureMask: "custom",
    customPixels: canonicalPixels(pixels),
    threshold: 3,
    referencePixelMode: "center",
    referencePixelCol: 0,
    referencePixelRow: 0,
    fluxMethod: "sum",
    centroidMethod: "moments",
  };
}

export function layerConfigCacheKey(config: ActiveLayerConfig): string {
  switch (config.method) {
    case "sap":
      return JSON.stringify({
        ...config,
        customPixels: config.apertureMask === "custom" ? canonicalPixels(config.customPixels) : [],
      });
    case "pld":
      return JSON.stringify({
        ...config,
        customPixels: config.apertureMask === "custom" ? canonicalPixels(config.customPixels) : [],
        pldCustomPixels:
          config.pldApertureMask === "custom" ? canonicalPixels(config.pldCustomPixels) : [],
        backgroundCustomPixels:
          config.backgroundApertureMask === "custom"
            ? canonicalPixels(config.backgroundCustomPixels)
            : [],
      });
    case "sff":
      return JSON.stringify({
        ...config,
        customPixels:
          config.inputSource === "tpf" && config.apertureMask === "custom"
            ? canonicalPixels(config.customPixels)
            : [],
        breakindex: config.breakindex ? [...config.breakindex] : null,
      });
  }
}

export function summarizeLayerConfig(
  config: ActiveLayerConfig,
  resolvedPixelCount?: number,
  apertureLabel?: string,
): string {
  const trimmedLabel = apertureLabel?.trim();
  const labelSuffix = trimmedLabel ? ` · ${trimmedLabel}` : "";
  const pixelSuffix =
    resolvedPixelCount !== undefined
      ? ` · ${resolvedPixelCount} ${resolvedPixelCount === 1 ? "Pixel" : "Pixels"}`
      : "";
  const suffix = `${labelSuffix}${pixelSuffix}`;
  switch (config.method) {
    case "sap":
      return `SAP · ${config.fluxMethod} · ${config.centroidMethod}${suffix}`;
    case "pld": {
      const orderText = config.pldOrder != null ? `order ${config.pldOrder}` : "auto order";
      return `PLD · ${orderText}${suffix}`;
    }
    case "sff":
      return `SFF · ${config.windows}w / ${config.bins}b${suffix}`;
  }
}

export function layerAperturePixels(
  layer: LightCurveLayer,
  resolvedPixels?: readonly number[],
): readonly number[] | null {
  if (resolvedPixels?.length) return resolvedPixels;
  if (layer.pixels?.length) return layer.pixels;
  if (layer.config.method === "sff" && layer.config.inputSource === "series") return null;
  if (layer.config.apertureMask === "custom" && layer.config.customPixels?.length) {
    return layer.config.customPixels;
  }
  return null;
}
