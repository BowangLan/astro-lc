import { expect, test } from "bun:test";
import { resolveActiveLayer } from "../src/features/studio/model/active-layer";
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

test("image aperture follows the only visible layer regardless of visibility change order", () => {
  const observation = {
    target: null,
    time: Float64Array.of(0),
    timeLabel: "days",
    series,
    quality: null,
    aperture: null,
    pixelFrames: {
      width: 4,
      height: 1,
      unit: null,
      values: Float32Array.of(1, 2, 3, 4),
      cadenceRows: Uint32Array.of(0),
      median: Float64Array.of(1, 2, 3, 4),
      min: 1,
      max: 4,
    },
  };
  expect(resolveActiveLayer(observation, apertures, noPixels, new Set()).layer?.id).toBe(
    "source:FLUX",
  );
  expect(
    resolveActiveLayer(observation, apertures, noPixels, new Set(["source:FLUX", "aperture:2"]))
      .layer?.aperture?.id,
  ).toBe(1);
  expect(
    resolveActiveLayer(observation, apertures, noPixels, new Set(["source:FLUX", "aperture:1"]))
      .layer?.aperture?.id,
  ).toBe(2);
  expect(
    resolveActiveLayer(observation, apertures.slice(0, 1), noPixels, new Set(["source:FLUX"])).layer
      ?.aperture?.id,
  ).toBe(1);
  expect(
    resolveActiveLayer(
      observation,
      apertures,
      new Map([[3, "red"]]),
      new Set(["source:FLUX", "aperture:1"]),
    ).layer?.id,
  ).toBe("source:FLUX");
  expect(
    resolveActiveLayer(
      observation,
      apertures,
      noPixels,
      new Set(["source:FLUX", "aperture:1", "aperture:2"]),
    ).layer,
  ).toBeNull();
  expect([...initialHiddenLayers(series)]).toEqual([]);
  expect(
    visibleLayerIds(series, apertures, noPixels, new Set(["source:FLUX", "aperture:2"])),
  ).toEqual(["aperture:1"]);
});

test("image layer defaults to PLD Flux for multiple visible layers, including when it is hidden", () => {
  const observation = {
    target: null,
    time: Float64Array.of(0),
    timeLabel: "days",
    series: [
      { name: "Other", unit: null, flux: Float64Array.of(1) },
      {
        name: "PLD Flux",
        unit: null,
        flux: Float64Array.of(2),
        processing: { method: "pld" as const, status: "ready" as const },
      },
    ],
    quality: null,
    aperture: null,
    pixelFrames: null,
  };
  const multi = resolveActiveLayer(observation, apertures, noPixels, new Set(["source:PLD Flux"]));
  expect(multi.count).toBe(3);
  expect(multi.layer?.id).toBe("source:PLD Flux");
  expect(multi.layer?.aperture).toBeNull();
  const single = resolveActiveLayer(
    observation,
    apertures,
    noPixels,
    new Set(["source:Other", "source:PLD Flux", "aperture:2"]),
  );
  expect(single.layer?.id).toBe("aperture:1");
  expect(single.layer?.aperture?.pixels).toEqual([0]);
  const none = resolveActiveLayer(
    observation,
    apertures,
    noPixels,
    new Set(["source:Other", "source:PLD Flux", "aperture:1", "aperture:2"]),
  );
  expect(none.layer).toBeNull();
});
