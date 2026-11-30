import { layerConfigCacheKey, summarizeLayerConfig } from "../model/light-curve-layer";
import { summarizeAperture } from "../model/saved-aperture";
import { StudioWindow } from "./studio-window";
import { useActiveDataset, useActiveLayerExtractions } from "../hooks/use-studio-store";

export function OperationsWindow() {
  const dataset = useActiveDataset();
  const extractedCurves = useActiveLayerExtractions();

  return (
    <StudioWindow label="Operations">
      <div className="min-h-0 flex-1 overflow-y-auto py-1">
        {dataset?.apertures?.length ? (
          <div className="pb-1">
            <p className="px-3 py-1 text-[0.6875rem] font-medium text-muted-foreground">
              Saved Apertures
            </p>
            {dataset.apertures.map((aperture) => (
              <p key={`aperture-${aperture.id}`} className="px-3 py-1 text-xs">
                {aperture.name} · {summarizeAperture(aperture)}
              </p>
            ))}
          </div>
        ) : null}
        {dataset?.layers?.length ? (
          <div>
            {dataset.apertures?.length ? (
              <p className="px-3 py-1 text-[0.6875rem] font-medium text-muted-foreground">Layers</p>
            ) : null}
            {dataset.layers.map((layer) => {
              const state = extractedCurves.get(layerConfigCacheKey(layer.config));
              const resolvedPixelCount =
                state?.status === "ready" ? state.aperturePixels?.length : layer.pixels?.length;
              return (
                <p key={layer.id} className="px-3 py-1 text-xs">
                  {layer.name} ·{" "}
                  {summarizeLayerConfig(layer.config, resolvedPixelCount, layer.apertureLabel)}
                </p>
              );
            })}
          </div>
        ) : null}
      </div>
    </StudioWindow>
  );
}
