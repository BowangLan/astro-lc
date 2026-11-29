import type { ApertureLayer } from "./aperture-layer";
import type { FluxSeries } from "./fits";

export function initialHiddenLayers(series: readonly FluxSeries[]): ReadonlySet<string> {
  const comparison = series.filter(({ name }) => name === "PDCSAP_FLUX" || name === "SAP_FLUX");
  const defaults = new Set(
    (comparison.length === 2 ? comparison : series.slice(0, 1)).map(({ name }) => name),
  );
  return new Set(
    series.filter(({ name }) => !defaults.has(name)).map(({ name }) => `source:${name}`),
  );
}

export function visibleLayerIds(
  series: readonly FluxSeries[],
  apertures: readonly ApertureLayer[],
  selectedPixels: ReadonlyMap<number, string>,
  hidden: ReadonlySet<string>,
): string[] {
  return [
    ...series.map(({ name }) => `source:${name}`),
    ...Array.from(selectedPixels.keys(), (index) => `pixel:${index}`),
    ...apertures.map(({ id }) => `aperture:${id}`),
  ].filter((id) => !hidden.has(id));
}
