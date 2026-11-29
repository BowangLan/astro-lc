import { useEffect, useMemo, useSyncExternalStore } from "react";
import type { FitsObservation } from "./fits";
import type { ActiveLayerConfig, LightCurveLayer } from "./light-curve-layer";
import { emptyLayerCurves, LayerExtractionStore } from "./layer-extraction-store";

const emptySnapshot = () => emptyLayerCurves;
const noopSubscribe = () => () => {};

export function useLayerExtractions(
  observation: FitsObservation | null | undefined,
  layers: readonly LightCurveLayer[],
  previewConfig: ActiveLayerConfig | null,
) {
  const store = useMemo(
    () => (observation ? new LayerExtractionStore(observation) : null),
    [observation],
  );

  useEffect(() => {
    if (!store) return;
    const configs: ActiveLayerConfig[] = layers.map((layer) => layer.config);
    if (!previewConfig) {
      store.request(configs);
      return;
    }
    configs.unshift(previewConfig);
    const delayMs = previewConfig.method === "sap" ? 60 : 120;
    const timer = window.setTimeout(() => store.request(configs), delayMs);
    return () => window.clearTimeout(timer);
  }, [store, layers, previewConfig]);

  useEffect(() => () => store?.close(), [store]);
  return useSyncExternalStore(
    store ? store.subscribe : noopSubscribe,
    store ? store.getSnapshot : emptySnapshot,
    emptySnapshot,
  );
}
