import { useEffect, useMemo, useSyncExternalStore } from "react";
import type { FitsObservation } from "./fits";
import { pldPreviewConfig } from "./light-curve-layer";
import type { ActiveLayerConfig, LightCurveLayer } from "./light-curve-layer";
import { emptyLayerCurves, LayerExtractionStore } from "./layer-extraction-store";

const emptySnapshot = () => emptyLayerCurves;

export function useLayerExtractions(
  observation: FitsObservation,
  layers: readonly LightCurveLayer[],
  aperturePreview: readonly number[] | null,
) {
  const store = useMemo(() => new LayerExtractionStore(observation), [observation]);

  useEffect(() => {
    const configs: ActiveLayerConfig[] = layers.map((layer) => layer.config);
    if (!aperturePreview?.length) {
      store.request(configs);
      return;
    }
    configs.unshift(pldPreviewConfig(aperturePreview));
    const timer = window.setTimeout(() => store.request(configs), 120);
    return () => window.clearTimeout(timer);
  }, [store, layers, aperturePreview]);

  useEffect(() => () => store.close(), [store]);
  return useSyncExternalStore(store.subscribe, store.getSnapshot, emptySnapshot);
}
