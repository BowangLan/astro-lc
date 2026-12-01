import { summarizeLayerConfig } from "../model/light-curve-layer";
import { summarizeAperture } from "../model/saved-aperture";
import { StudioWindow } from "./studio-window";
import { useActiveDataset, useLayerSnapshot } from "../hooks/use-studio-store";

export function OperationsWindow() {
  const dataset = useActiveDataset();
  const { layers } = useLayerSnapshot();
  return (
    <StudioWindow label="Operations">
      <div className="min-h-0 flex-1 overflow-y-auto py-1">
        {dataset?.apertures?.length ? (
          <div className="pb-1">
            <p className="px-3 py-1 text-[0.6875rem] font-medium text-muted-foreground">
              Saved Apertures
            </p>
            {dataset.apertures.map((aperture) => (
              <p key={aperture.id} className="px-3 py-1 text-xs">
                {aperture.name} · {summarizeAperture(aperture)}
              </p>
            ))}
          </div>
        ) : null}
        {layers
          .filter((layer) => layer.config)
          .map((layer) => (
            <p key={layer.id} className="px-3 py-1 text-xs">
              {layer.name} ·{" "}
              {summarizeLayerConfig(
                layer.config!,
                layer.aperture?.pixelCount ?? undefined,
                layer.aperture?.label ?? undefined,
              )}
            </p>
          ))}
      </div>
    </StudioWindow>
  );
}
