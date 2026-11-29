import { useMemo } from "react";
import { Button } from "@/components/ui/button";
import { thresholdPldPixels } from "@/lib/correctors/pldcorrector/pldcorrector";
import type { FitsPixelFrames } from "./fits";
import { canonicalPixels } from "./light-curve-layer";

/** Compact median-frame pixel grid for choosing custom aperture masks inside the layer dialog. */
export function InlineMaskPicker({
  frames,
  pixels,
  selectedStudioPixels,
  minPixels = 1,
  onChange,
}: {
  frames: FitsPixelFrames;
  pixels: readonly number[];
  selectedStudioPixels?: readonly number[];
  minPixels?: number;
  onChange: (next: number[]) => void;
}) {
  const active = useMemo(() => new Set(pixels), [pixels]);
  const { min, span } = useMemo(() => {
    let low = Infinity;
    let high = -Infinity;
    for (let i = 0; i < frames.median.length; i++) {
      const value = frames.median[i];
      if (!Number.isFinite(value)) continue;
      if (value < low) low = value;
      if (value > high) high = value;
    }
    return { min: Number.isFinite(low) ? low : 0, span: high > low ? high - low : 1 };
  }, [frames.median]);

  const pipelineIndices = useMemo(
    () =>
      frames.pipelineMask ? frames.pipelineMask.flatMap((on, index) => (on ? [index] : [])) : [],
    [frames.pipelineMask],
  );

  const thresholdIndices = useMemo(
    () => thresholdPldPixels(frames.median, frames.width, frames.height),
    [frames.median, frames.width, frames.height],
  );

  function togglePixel(index: number) {
    const next = new Set(active);
    if (next.has(index)) next.delete(index);
    else next.add(index);
    onChange(canonicalPixels([...next]));
  }

  // Render rows top-to-bottom (highest row index first, matching PixelChart display orientation).
  const rows = Array.from({ length: frames.height }, (_, i) => frames.height - 1 - i);
  const cols = Array.from({ length: frames.width }, (_, i) => i);

  return (
    <div className="space-y-2 rounded-lg border bg-muted/30 p-2.5">
      <div className="flex flex-wrap items-center justify-between gap-1.5 text-xs">
        <span className="text-muted-foreground">
          {active.size} {active.size === 1 ? "pixel" : "pixels"} selected
          {minPixels > 1 ? ` (min ${minPixels})` : ""}
        </span>
        <div className="flex flex-wrap gap-1">
          {selectedStudioPixels?.length ? (
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => onChange(canonicalPixels(selectedStudioPixels))}
            >
              Use Selected ({selectedStudioPixels.length})
            </Button>
          ) : null}
          {pipelineIndices.length ? (
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => onChange(pipelineIndices)}
            >
              Pipeline
            </Button>
          ) : null}
          {thresholdIndices.length ? (
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => onChange(thresholdIndices)}
            >
              Threshold
            </Button>
          ) : null}
          {active.size > 0 ? (
            <Button type="button" size="xs" variant="ghost" onClick={() => onChange([])}>
              Clear
            </Button>
          ) : null}
        </div>
      </div>
      <div className="flex justify-center overflow-x-auto py-0.5">
        <div
          role="group"
          aria-label="Custom aperture pixel grid"
          className="grid gap-0.5"
          style={{
            gridTemplateColumns: `repeat(${frames.width}, minmax(14px, 22px))`,
          }}
        >
          {rows.map((row) =>
            cols.map((col) => {
              const index = row * frames.width + col;
              const value = frames.median[index];
              const finite = Number.isFinite(value);
              const intensity = finite
                ? Math.sqrt(Math.max(0, Math.min(1, (value - min) / span)))
                : 0;
              const isSelected = active.has(index);
              return (
                <button
                  key={index}
                  type="button"
                  aria-pressed={isSelected}
                  aria-label={`Pixel (${col + 1}, ${row + 1})`}
                  title={`Pixel (${col + 1}, ${row + 1})${finite ? `: ${value.toPrecision(4)}` : ": NaN"}`}
                  onClick={() => togglePixel(index)}
                  className="aspect-square cursor-pointer rounded-[2px] border transition-transform focus-visible:outline-2 focus-visible:outline-ring"
                  style={{
                    backgroundColor: finite
                      ? `color-mix(in oklab, var(--color-sky-400) ${Math.round(intensity * 75 + 10)}%, var(--background))`
                      : "var(--muted)",
                    borderColor: isSelected ? "var(--color-amber-400)" : "transparent",
                    boxShadow: isSelected ? "inset 0 0 0 1.5px var(--color-amber-400)" : undefined,
                  }}
                />
              );
            }),
          )}
        </div>
      </div>
    </div>
  );
}
