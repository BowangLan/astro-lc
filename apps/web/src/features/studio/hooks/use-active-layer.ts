import { useLayerSnapshot } from "./use-studio-store";

export function useActiveLayer() {
  const snapshot = useLayerSnapshot();
  return { layer: snapshot.activeLayer, count: snapshot.visibleLayerCount };
}
