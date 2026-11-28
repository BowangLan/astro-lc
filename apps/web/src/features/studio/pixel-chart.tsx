import { useEffect, useMemo, useRef } from "react";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import type { FitsPixelFrames } from "./fits";

const low = [13, 24, 42];
const high = [231, 243, 252];
const missing = [93, 85, 106];
const scaleFormat = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumSignificantDigits: 3,
});
const config = {
  low: { color: `rgb(${low})` },
  high: { color: `rgb(${high})` },
} satisfies ChartConfig;

export function PixelChart({
  frames,
  pixels,
  caption,
}: {
  frames: FitsPixelFrames;
  pixels: FitsPixelFrames["values"];
  caption: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { width, height, min, max, unit } = frames;
  const hasFinitePixels = useMemo(() => pixels.some(Number.isFinite), [pixels]);

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(width, height);
    const divisor = Number.isFinite(max - min) ? 1 : 2;
    const range = max / divisor - min / divisor;

    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const flux = pixels[row * width + column];
        // Keep the FITS image origin at the lower left.
        const offset = ((height - 1 - row) * width + column) * 4;
        const fraction = range > 0 ? (flux / divisor - min / divisor) / range : 0.5;
        const isFinite = Number.isFinite(flux);
        for (let channel = 0; channel < 3; channel++) {
          image.data[offset + channel] = isFinite
            ? low[channel] + fraction * (high[channel] - low[channel])
            : missing[channel];
        }
        image.data[offset + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }, [height, max, min, pixels, width]);

  return (
    <ChartContainer
      config={config}
      className="relative min-h-0 aspect-auto min-w-0 flex-1 overflow-hidden"
    >
      <div className="absolute inset-0 flex min-h-0 min-w-0 flex-col gap-1.5">
        <div className="relative min-h-0 flex-1">
          <canvas
            ref={canvas}
            role="img"
            aria-label={`${caption}, ${width} by ${height} pixel flux image`}
            className="absolute inset-0 size-full object-contain [image-rendering:pixelated]"
            width={width}
            height={height}
          />
        </div>
        <div className="flex min-w-0 items-center justify-between gap-2 text-[0.625rem] text-muted-foreground">
          <span className="shrink-0 tabular-nums">
            {width} × {height} px
          </span>
          {hasFinitePixels ? (
            <div
              className="flex min-w-0 items-center gap-1 font-mono tabular-nums"
              title={`Flux${unit ? ` (${unit})` : ""}: ${min} to ${max}`}
            >
              <span className="truncate">{scaleFormat.format(min)}</span>
              <span
                aria-hidden="true"
                className="h-1.5 w-6 min-w-2 shrink rounded-full"
                style={{
                  background: "linear-gradient(90deg, var(--color-low), var(--color-high))",
                }}
              />
              <span className="truncate">{scaleFormat.format(max)}</span>
            </div>
          ) : (
            <span>No finite pixels</span>
          )}
        </div>
      </div>
    </ChartContainer>
  );
}
