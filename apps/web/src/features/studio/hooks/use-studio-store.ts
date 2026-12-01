import { useSyncExternalStore } from "react";
import { selectActiveDataset } from "../state/studio-store";
import type { StudioActions, StudioDataset, StudioState } from "../state/studio-store";
import { useStudioStoreInstance } from "../state/studio-store-context";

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

/** Subscribes to published derived identity, including extraction-only changes. */
export function useLayerSnapshot() {
  const store = useStudioStoreInstance();
  const id = useStudioSelector((state) => state.activeId);
  return useSyncExternalStore(store.subscribe, () => store.getLayerSnapshot(id));
}
