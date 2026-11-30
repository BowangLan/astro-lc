import type { FitsObservation } from "./fits";
import { apertureColor, fluxColor } from "./layer-colors";
import { visibleLayerIds } from "./layer-visibility";
import { pixelCoordinates } from "./pixel-selection";
import type { PixelSelection } from "./pixel-selection";

export interface FocusableLayer {
  id: number;
  name: string;
  pixels?: readonly number[];
}

export interface ActiveLayerSummary<T extends FocusableLayer = FocusableLayer> {
  id: string;
  label: string;
  color: string;
  aperture: T | null;
}

export interface ActiveLayerResult<T extends FocusableLayer = FocusableLayer> {
  layer: ActiveLayerSummary<T> | null;
  count: number;
}

export function resolveActiveLayer<T extends FocusableLayer>(
  observation: FitsObservation | null | undefined,
  apertures: readonly T[],
  selectedPixels: PixelSelection,
  hidden: ReadonlySet<string> | undefined,
): ActiveLayerResult<T> {
  if (!observation || !hidden) return { layer: null, count: 0 };
  const visible = visibleLayerIds(observation.series, apertures, selectedPixels, hidden);
  if (visible.length === 0) return { layer: null, count: 0 };
  // Multiple visible curves share the original image; its source is independent of
  // whether that curve itself is enabled in the flux chart.
  const defaultSource =
    observation.series.find((item) => item.processing?.method === "pld") ?? observation.series[0];
  const id = visible.length > 1 && defaultSource ? `source:${defaultSource.name}` : visible[0];
  const aperture = apertures.find((item) => id === `aperture:${item.id}`);
  if (aperture)
    return {
      layer: { id, label: aperture.name, color: apertureColor(aperture.id), aperture },
      count: visible.length,
    };
  const sourceIndex = observation.series.findIndex((item) => id === `source:${item.name}`);
  if (sourceIndex >= 0) {
    const source = observation.series[sourceIndex];
    return {
      layer: {
        id,
        label: source.name,
        color: fluxColor(source.name, sourceIndex),
        aperture: null,
      },
      count: visible.length,
    };
  }
  for (const [index, color] of selectedPixels) {
    if (id !== `pixel:${index}` || !observation.pixelFrames) continue;
    const { column, row } = pixelCoordinates(index, observation.pixelFrames.width);
    return {
      layer: { id, label: `Pixel (${column + 1}, ${row + 1})`, color, aperture: null },
      count: visible.length,
    };
  }
  return { layer: null, count: visible.length };
}
