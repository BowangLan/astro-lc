import { useEffect, useMemo, useSyncExternalStore } from "react";
import {
  analysisSources,
  defaultPeriodAnalysis,
  pixelAnalysisSources,
  analysisFluxInput,
  observationTimeInDays,
} from "../model/period-analysis";
import { emptyLayers } from "../state/studio-store";
import { idlePeriodAnalysis } from "../state/period-analysis-store";
import { useStudioStoreInstance } from "../state/studio-store-context";
import { useActiveLayer } from "./use-active-layer";
import {
  useActiveDataset,
  useActiveLayerExtractions,
  useStudioActions,
  useStudioSelector,
} from "./use-studio-store";

const noSubscribe = () => () => {};
const idleSnapshot = () => idlePeriodAnalysis;

export function usePeriodAnalysis() {
  const dataset = useActiveDataset();
  const observation = dataset?.observation;
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const extractions = useActiveLayerExtractions();
  const layers = dataset?.layers ?? emptyLayers;
  const settings = dataset?.analysis ?? defaultPeriodAnalysis;
  const { layer: activeLayer, count: visibleLayerCount } = useActiveLayer();
  const sourceId = activeLayer?.id ?? null;
  const pixels = useMemo(
    () => (observation ? pixelAnalysisSources(observation, selectedPixels) : []),
    [observation, selectedPixels],
  );
  const sources = useMemo(
    () => (observation ? analysisSources(observation, layers, extractions, pixels) : []),
    [observation, layers, extractions, pixels],
  );
  const source = sources.find((item) => item.id === sourceId);
  const removeOutliers = sourceId ? (dataset?.outlierLayers?.has(sourceId) ?? false) : false;
  const sourceFlux = source?.flux;
  const sourceError = source?.fluxError;
  const sourceStatus = source?.status;
  const sourceUnit = source?.unit;
  const input = useMemo(() => {
    if (!observation || !sourceFlux || sourceStatus || !sourceId) return { curve: null };
    try {
      return {
        curve: analysisFluxInput(
          observationTimeInDays(observation),
          {
            id: sourceId,
            label: "",
            unit: sourceUnit ?? null,
            flux: sourceFlux,
            fluxError: sourceError,
          },
          settings.hideFlagged ? observation.quality?.flags : undefined,
          removeOutliers,
          { unit: "d", referenceBjd: observation.metadata?.bjdRef ?? null },
        ),
      };
    } catch (error) {
      return {
        curve: null,
        error: error instanceof Error ? error.message : "Could not prepare flux.",
      };
    }
  }, [
    observation,
    sourceId,
    sourceFlux,
    sourceError,
    sourceStatus,
    sourceUnit,
    settings.hideFlagged,
    removeOutliers,
  ]);
  const instance = useStudioStoreInstance();
  const store = instance.getAnalysisStore(dataset?.id ?? null);
  const { configureAnalysis } = useStudioActions();
  const snapshot = useSyncExternalStore(
    store?.subscribe ?? noSubscribe,
    store?.getSnapshot ?? idleSnapshot,
    idleSnapshot,
  );
  useEffect(() => {
    if (store?.request(input.curve, settings.search) && settings.selectedIndex !== null)
      configureAnalysis({ selectedIndex: null });
  }, [store, input.curve, settings.search, settings.selectedIndex, configureAnalysis]);
  const error =
    input.error ??
    (sourceId && !source
      ? "The source layer was removed."
      : source?.status === "unavailable"
        ? (source.message ?? "The source layer is unavailable.")
        : null);
  const currentSnapshot =
    store && !store.matches(input.curve, settings.search)
      ? input.curve
        ? { status: "pending" as const }
        : idlePeriodAnalysis
      : snapshot;
  return {
    dataset,
    settings,
    activeLayer,
    visibleLayerCount,
    source,
    snapshot: currentSnapshot,
    error,
    pendingMessage: source?.status === "pending" ? "Waiting for the source flux layer…" : null,
    configureAnalysis,
  };
}
