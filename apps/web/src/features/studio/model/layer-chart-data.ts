import type { Cadence } from "./layer-cadences";
import type { LayerSnapshot } from "./layer-snapshot";

export interface LayerChartSeries {
  id: string;
  label: string;
  color: string;
  line: boolean;
  breakAtMissing: boolean;
  points: Cadence[];
}

/** Display-only normalization never changes the canonical processed data. */
export function layerChartSeries(
  layer: LayerSnapshot,
  normalize: boolean,
): LayerChartSeries | null {
  if (layer.data.status !== "ready") return null;
  let points = layer.data.processed.points;
  if (normalize && points.length) {
    const sorted = layer.data.processed.curve.flux.slice().sort();
    const middle = Math.floor(sorted.length / 2);
    const median = sorted.length % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
    if (!(median > 0)) return null;
    points = points.map((point) => ({ ...point, flux: point.flux / median }));
  }
  return {
    id: layer.id,
    label: layer.label,
    color: layer.color,
    line: layer.line,
    breakAtMissing: true,
    points,
  };
}

export function layerHistogram(layer: LayerSnapshot | null) {
  const flux = layer?.data.status === "ready" ? layer.data.processed.curve.flux : null;
  const count = flux?.length ?? 0;
  if (!flux || !count) return { bins: [], count: 0 };
  let min = Infinity;
  let max = -Infinity;
  for (const value of flux) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  const size = min === max ? 1 : Math.min(32, Math.ceil(Math.sqrt(count)));
  const width = (max - min) / size;
  const bins = Array.from({ length: size }, (_, index) => ({
    index,
    lower: min + index * width,
    center: min + (index + 0.5) * width,
    upper: index === size - 1 ? max : min + (index + 1) * width,
    count: 0,
  }));
  for (const value of flux) {
    const index = width > 0 ? Math.min(size - 1, Math.floor((value - min) / width)) : 0;
    bins[index].count++;
  }
  return { bins, count };
}

/** Formatting only: aperture selection and counts were already resolved in the snapshot. */
export function layerApertureLabel(layer: LayerSnapshot): string | null {
  const aperture = layer.aperture;
  if (!aperture || aperture.pixelCount === null) return null;
  const label =
    aperture.label ??
    (aperture.kind === "threshold"
      ? "Threshold Aperture"
      : aperture.kind === "pipeline"
        ? "Pipeline Aperture"
        : aperture.kind === "full stamp"
          ? "Full Pixel Stamp"
          : null);
  const count = `${aperture.pixelCount} ${aperture.pixelCount === 1 ? "pixel" : "pixels"}`;
  return [layer.label, label, count].filter(Boolean).join(" · ");
}

/** Distinguish transport/selection states before explaining local histogram filters. */
export function layerDistributionStatus(layer: LayerSnapshot | null): string | null {
  if (!layer) return "Show a light curve layer to inspect its distribution.";
  if (layer.data.status === "pending") return "Waiting for the active light curve…";
  if (layer.data.status === "unavailable") return layer.data.message;
  return layer.data.processed.curve.flux.length
    ? null
    : "No retained flux values match the layer settings.";
}
