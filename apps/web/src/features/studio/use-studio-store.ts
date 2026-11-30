import { useSyncExternalStore } from "react";
import { emptyLayerCurves } from "./layer-extraction-store";
import type { LayerCurveState } from "./layer-extraction-store";
import { selectActiveDataset } from "./studio-store";
import type { StudioActions, StudioDataset, StudioState } from "./studio-store";
import { useStudioStoreInstance } from "./studio-store-context";

const noopSubscribe = () => () => {};
const emptyExtractionsSnapshot = () => emptyLayerCurves;

export function useStudioSelector<T>(selector: (state: StudioState) => T): T {
  const store = useStudioStoreInstance();
  return useSyncExternalStore(store.subscribe, () => selector(store.getSnapshot()));
}

export function useStudioActions(): StudioActions {
  return useStudioStoreInstance().actions;
}

export function useActiveDataset(): StudioDataset | undefined {
  return useStudioSelector(selectActiveDataset);
}

export function useActiveLayerExtractions(): ReadonlyMap<string, LayerCurveState> {
  const store = useStudioStoreInstance();
  const activeId = useStudioSelector((state) => state.activeId);
  const extractionStore = store.getExtractionStore(activeId);
  return useSyncExternalStore(
    extractionStore ? extractionStore.subscribe : noopSubscribe,
    extractionStore ? extractionStore.getSnapshot : emptyExtractionsSnapshot,
    emptyExtractionsSnapshot,
  );
}
