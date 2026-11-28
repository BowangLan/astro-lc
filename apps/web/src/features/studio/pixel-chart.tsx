import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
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
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const hoveredPixel =
    hoveredIndex !== null && hoveredIndex < pixels.length
      ? {
          column: hoveredIndex % width,
          row: Math.floor(hoveredIndex / width),
          flux: pixels[hoveredIndex],
        }
      : null;
  const hoverLabel = hoveredPixel && pixelLabel(hoveredPixel, unit);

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
            onPointerMove={(event) => {
              if (event.pointerType !== "touch")
                setHoveredIndex(pixelAtPointer(event, width, height));
            }}
            onPointerLeave={() => setHoveredIndex(null)}
          />
          {hoveredPixel ? (
            <svg
              aria-hidden="true"
              viewBox={`0 0 ${width} ${height}`}
              className="pointer-events-none absolute inset-0 size-full"
            >
              <rect
                x={hoveredPixel.column}
                y={height - 1 - hoveredPixel.row}
                width={1}
                height={1}
                fill="none"
                stroke="var(--color-sky-400)"
                strokeWidth={1.5}
                vectorEffect="non-scaling-stroke"
              />
            </svg>
          ) : null}
        </div>
        <div className="flex min-w-0 items-center justify-between gap-2 text-[0.625rem] leading-4 text-muted-foreground">
          {hoverLabel ? (
            <span className="truncate font-mono text-foreground tabular-nums" title={hoverLabel}>
              {hoverLabel}
            </span>
          ) : (
            <>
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
            </>
          )}
        </div>
      </div>
    </ChartContainer>
  );
}

function pixelAtPointer(event: PointerEvent<HTMLCanvasElement>, width: number, height: number) {
  const bounds = event.currentTarget.getBoundingClientRect();
  // Match the centered, aspect-ratio-preserving fit used by the canvas and outline.
  const scale = Math.min(bounds.width / width, bounds.height / height);
  if (scale <= 0) return null;
  const left = bounds.left + (bounds.width - width * scale) / 2;
  const top = bounds.top + (bounds.height - height * scale) / 2;
  const column = Math.floor((event.clientX - left) / scale);
  const row = height - 1 - Math.floor((event.clientY - top) / scale);
  return column >= 0 && column < width && row >= 0 && row < height ? row * width + column : null;
}

function pixelLabel(
  { column, row, flux }: { column: number; row: number; flux: number },
  unit: string | null,
) {
  const value = Number.isFinite(flux) ? `${flux}${unit ? ` ${unit}` : ""}` : "No data";
  return `(${column + 1}, ${row + 1}) · ${value}`;
}
