import { useSyncExternalStore } from "react";
import { defaultPeriodAnalysis } from "../model/period-analysis";
import { idlePeriodAnalysis } from "../state/period-analysis-store";
import { useStudioStoreInstance } from "../state/studio-store-context";
import { useActiveDataset, useStudioActions, useLayerSnapshot } from "./use-studio-store";

const noSubscribe = () => () => {};
const idleSnapshot = () => idlePeriodAnalysis;

export function usePeriodAnalysis() {
  const dataset = useActiveDataset();
  const settings = dataset?.analysis ?? defaultPeriodAnalysis;
  const { activeLayer, visibleLayerCount } = useLayerSnapshot();
  const source = activeLayer;
  const instance = useStudioStoreInstance();
  const store = instance.getAnalysisStore(dataset?.id ?? null);
  const { configureAnalysis } = useStudioActions();
  const snapshot = useSyncExternalStore(
    store?.subscribe ?? noSubscribe,
    store?.getSnapshot ?? idleSnapshot,
    idleSnapshot,
  );
  const input = instance.getAnalysisInput(dataset?.id ?? null);
  const error = input.error ?? (source?.data.status === "unavailable" ? source.data.message : null);
  return {
    dataset,
    settings,
    activeLayer,
    visibleLayerCount,
    source,
    snapshot,
    error,
    pendingMessage: source?.data.status === "pending" ? "Waiting for the source flux layer…" : null,
    configureAnalysis,
  };
}
