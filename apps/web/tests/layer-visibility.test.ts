import { expect, test } from "bun:test";
import { resolveActiveLayerId } from "../src/features/studio/model/active-layer";
import {
  initialHiddenLayers,
  visibleLayerIds,
} from "../src/features/studio/model/layer-visibility";
import type { FluxSeries } from "../src/features/studio/model/fits";

const series: FluxSeries[] = [{ name: "FLUX", unit: null, flux: Float64Array.of(1) }];
const apertures = [
  { id: 1, name: "A", pixels: [0] },
  { id: 2, name: "B", pixels: [1] },
];
const noPixels = new Map<number, string>();

test("focus selects a visible layer and never falls back to a hidden source", () => {
  const visible = visibleLayerIds(series, apertures, noPixels, new Set());
  expect(resolveActiveLayerId(visible, "aperture:2")).toBe("aperture:2");
  expect(resolveActiveLayerId(visible, "missing")).toBe("source:FLUX");
  const only = visibleLayerIds(series, apertures, noPixels, new Set(["source:FLUX", "aperture:2"]));
  expect(resolveActiveLayerId(only, "source:FLUX")).toBe("aperture:1");
  expect(resolveActiveLayerId([], "aperture:1")).toBeNull();
  expect([...initialHiddenLayers(series)]).toEqual([]);
});
