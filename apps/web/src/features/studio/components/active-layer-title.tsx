import type { ActiveLayerSummary } from "../model/active-layer";

/** Shared window title for the visibility-derived active flux layer. */
export function ActiveLayerTitle({
  layer,
  visibleLayerCount,
  hasDataset,
}: {
  layer: ActiveLayerSummary | null;
  visibleLayerCount: number;
  hasDataset: boolean;
}) {
  if (layer)
    return (
      <span className="inline-flex min-w-0 items-center gap-1.5" title={layer.label}>
        <span
          aria-hidden="true"
          className="size-2 shrink-0 rounded-full"
          style={{ backgroundColor: layer.color }}
        />
        <span className="truncate">{layer.label}</span>
      </span>
    );
  return visibleLayerCount === 0 && hasDataset ? (
    <span className="min-w-0 truncate">No visible layers</span>
  ) : null;
}
