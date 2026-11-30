import { useMemo } from "react";
import { resolveActiveLayer } from "../model/active-layer";
import type { ActiveLayerResult, FocusableLayer } from "../model/active-layer";
import { layerAperturePixels, layerConfigCacheKey } from "../model/light-curve-layer";
import { emptyLayers } from "../state/studio-store";
import { useActiveDataset, useActiveLayerExtractions, useStudioSelector } from "./use-studio-store";

export function useActiveLayer(): ActiveLayerResult<FocusableLayer> {
  const dataset = useActiveDataset();
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const extractedCurves = useActiveLayerExtractions();

  const observation = dataset?.observation;
  const layers = dataset?.layers ?? emptyLayers;
  const hiddenLayers = dataset?.hiddenLayers;

  const focusableLayers = useMemo<readonly FocusableLayer[]>(
    () =>
      layers.map((layer) => {
        const state = extractedCurves.get(layerConfigCacheKey(layer.config));
        const resolved = state?.status === "ready" ? state.aperturePixels : undefined;
        return {
          id: layer.id,
          name: layer.name,
          pixels: layerAperturePixels(layer, resolved) ?? undefined,
        };
      }),
    [layers, extractedCurves],
  );

  return useMemo(
    () => resolveActiveLayer(observation, focusableLayers, selectedPixels, hiddenLayers),
    [observation, focusableLayers, selectedPixels, hiddenLayers],
  );
}
