import { useSyncExternalStore } from "react";
import { emptyLayerCurves } from "../state/layer-extraction-store";
import type { LayerCurveState } from "../state/layer-extraction-store";
import { selectActiveDataset } from "../state/studio-store";
import type { StudioActions, StudioDataset, StudioState } from "../state/studio-store";
import { useStudioStoreInstance } from "../state/studio-store-context";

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
