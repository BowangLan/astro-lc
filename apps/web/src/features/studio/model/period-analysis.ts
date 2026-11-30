import type { FluxInput, LightCurveTimeMetadata } from "../../../lib/lightcurve/light-curve-data";
import type { PeriodSearchOptions } from "@/lib/periodogram/period-search/period-search-types";
import type { FitsObservation } from "./fits";
import { readLayerCadences } from "./layer-cadences";
import { layerConfigCacheKey, methodShortLabel } from "./light-curve-layer";
import type { LightCurveLayer } from "./light-curve-layer";

export type AnalysisChartMode = "scatter" | "line";
export interface PeriodAnalysisSettings {
  search: PeriodSearchOptions;
  hideFlagged: boolean;
  selectedIndex: number | null;
  periodogramMode: AnalysisChartMode;
}

export const defaultPeriodAnalysis: PeriodAnalysisSettings = {
  search: {
    method: "bls",
    flatten: true,
    windowLength: 101,
    frequencyFactor: 10,
    durations: [0.05, 0.1, 0.15, 0.2, 0.25, 0.33],
  },
  hideFlagged: false,
  selectedIndex: null,
  periodogramMode: "line",
};

export interface AnalysisSource {
  id: string;
  label: string;
  unit: string | null;
  flux: Float64Array | null;
  fluxError?: Float64Array;
  status?: "pending" | "unavailable";
  message?: string;
}

export function analysisSources(
  observation: FitsObservation,
  layers: readonly LightCurveLayer[],
  extracted: ReadonlyMap<
    string,
    {
      status: "pending" | "ready" | "unavailable";
      flux?: Float64Array;
      fluxError?: Float64Array;
      message?: string;
      curve?: { fluxUnit?: string | null };
    }
  >,
  pixels: readonly AnalysisSource[],
): AnalysisSource[] {
  const sources: AnalysisSource[] = observation.series.map((series) => ({
    id: `source:${series.name}`,
    label: series.name,
    unit: series.unit,
    flux: series.flux,
    fluxError: series.fluxError,
    status: series.processing?.status === "unavailable" ? "unavailable" : undefined,
    message: series.processing?.message,
  }));
  for (const layer of layers) {
    const state = extracted.get(layerConfigCacheKey(layer.config));
    sources.push({
      id: `aperture:${layer.id}`,
      label: `${layer.name} · ${methodShortLabel(layer.config.method)}`,
      unit:
        state?.status === "ready" && state.curve?.fluxUnit !== undefined
          ? state.curve.fluxUnit
          : (observation.pixelFrames?.unit ?? observation.series[0]?.unit ?? null),
      flux: state?.status === "ready" ? (state.flux ?? null) : null,
      fluxError: state?.status === "ready" ? state.fluxError : undefined,
      status: state?.status === "ready" ? undefined : (state?.status ?? "pending"),
      message: state?.status === "unavailable" ? state.message : undefined,
    });
  }
  return [...sources, ...pixels];
}

export function pixelAnalysisSources(
  observation: FitsObservation,
  pixels: ReadonlyMap<number, string>,
): AnalysisSource[] {
  const sources: AnalysisSource[] = [];
  const frames = observation.pixelFrames;
  if (frames)
    for (const pixel of pixels.keys()) {
      const size = frames.width * frames.height;
      sources.push({
        id: `pixel:${pixel}`,
        label: `Pixel (${(pixel % frames.width) + 1}, ${Math.floor(pixel / frames.width) + 1})`,
        unit: frames.unit,
        flux: Float64Array.from(frames.cadenceRows, (row) => frames.values[row * size + pixel]),
        fluxError: frames.errors
          ? Float64Array.from(frames.cadenceRows, (row) => frames.errors![row * size + pixel])
          : undefined,
      });
    }
  return sources;
}

export function observationTimeInDays(observation: FitsObservation): Float64Array {
  // Older in-memory observations predate timeUnit; standard mission time labels are in days.
  const unit = (
    observation.timeUnit ??
    (/\b(?:days?|BJD|BTJD|BKJD|MJD|JD)\b/i.test(observation.timeLabel) ? "d" : "")
  )
    .trim()
    .toLowerCase();
  const factor =
    ["d", "day", "days"].includes(unit) || /^(?:bjd|jd)\s*-/.test(unit)
      ? 1
      : ["s", "sec", "second", "seconds"].includes(unit)
        ? 1 / 86400
        : ["h", "hr", "hour", "hours"].includes(unit)
          ? 1 / 24
          : ["min", "minute", "minutes"].includes(unit)
            ? 1 / 1440
            : ["ms"].includes(unit)
              ? 1 / 86400000
              : NaN;
  if (!Number.isFinite(factor))
    throw new Error(
      `Period analysis needs a recognized time unit; this observation uses ${observation.timeUnit ?? "an unspecified unit"}.`,
    );
  return factor === 1
    ? observation.time
    : Float64Array.from(observation.time, (time) => time * factor);
}

export function analysisFluxInput(
  time: Float64Array,
  source: AnalysisSource,
  quality: Float64Array | undefined,
  removeOutliers: boolean,
  timeMetadata: LightCurveTimeMetadata = { unit: "d" },
): FluxInput | null {
  if (!source.flux || source.status) return null;
  const points = readLayerCadences(
    time,
    (index) => source.flux![index],
    quality,
    removeOutliers,
  ).filter((point) => Number.isFinite(point.time));
  return {
    time: Float64Array.from(points, (point) => point.time),
    flux: Float64Array.from(points, (point) => point.flux),
    fluxError: source.fluxError
      ? Float64Array.from(points, (point) => source.fluxError![point.index])
      : undefined,
    sourceIndices: Uint32Array.from(points, (point) => point.index),
    timeMetadata,
    fluxUnit: source.unit,
  };
}

export function effectivePeriodIndex(selected: number | null, best: number, count: number) {
  return selected !== null && Number.isInteger(selected) && selected >= 0 && selected < count
    ? selected
    : best;
}
