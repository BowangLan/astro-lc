import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import { matchingChartRows } from "../model/chart-data";
import { pixelChartData } from "../model/chart-data-adapters";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import type { FitsPixelFrames } from "../model/fits";
import { pixelCoordinates } from "../model/pixel-selection";
import type { PixelSelection, PixelSelectionMode } from "../model/pixel-selection";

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
  selectedPixels,
  aperturePixels,
  onSelectPixels,
  highlightedIndex = null,
  onHoverPixel,
}: {
  frames: FitsPixelFrames;
  pixels: FitsPixelFrames["values"];
  caption: string;
  selectedPixels: PixelSelection;
  aperturePixels?: readonly number[];
  onSelectPixels: (indices: readonly number[], mode: PixelSelectionMode) => void;
  highlightedIndex?: number | null;
  onHoverPixel?: (index: number | null) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { width, height, unit } = frames;
  const apertureMask = useMemo(
    () => (aperturePixels ? new Set(aperturePixels) : null),
    [aperturePixels],
  );
  const { filters, setFilters } = useChartFilters("pixel-coordinates");
  const data = useMemo(
    () => pixelChartData(pixels, width, unit, apertureMask),
    [pixels, width, unit, apertureMask],
  );
  const matchingRows = useMemo(() => matchingChartRows(data, filters), [data, filters]);
  const eligible = useMemo(() => {
    const mask = new Uint8Array(pixels.length);
    if (matchingRows) for (const row of matchingRows) mask[row] = 1;
    else mask.fill(1);
    return mask;
  }, [pixels.length, matchingRows]);
  const interactive = apertureMask === null;
  const min = apertureMask ? Math.min(0, frames.min) : frames.min;
  const max = apertureMask ? Math.max(0, frames.max) : frames.max;
  const hasFinitePixels = useMemo(
    () =>
      pixels.some(
        (value, index) => (apertureMask && !apertureMask.has(index)) || Number.isFinite(value),
      ),
    [pixels, apertureMask],
  );
  const { hoveredIndex, setHoveredIndex, preview, pointerHandlers } = usePixelDrag(
    width,
    height,
    (indices, mode) => {
      const matching = indices.filter((index) => eligible[index]);
      if (matching.length) onSelectPixels(matching, mode);
    },
    onHoverPixel,
  );
  const hoveredPixel =
    hoveredIndex !== null && hoveredIndex < pixels.length
      ? {
          ...pixelCoordinates(hoveredIndex, width),
          flux: apertureMask && !apertureMask.has(hoveredIndex) ? 0 : pixels[hoveredIndex],
        }
      : null;
  const hoverLabel =
    hoveredPixel &&
    `${pixelLabel(hoveredPixel, unit)}${hoveredIndex !== null && !eligible[hoveredIndex] ? " · filtered out" : ""}`;

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(width, height);
    const divisor = Number.isFinite(max - min) ? 1 : 2;
    const range = max / divisor - min / divisor;

    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const index = row * width + column;
        const flux = apertureMask && !apertureMask.has(index) ? 0 : pixels[index];
        // Keep the FITS image origin at the lower left.
        const offset = ((height - 1 - row) * width + column) * 4;
        const fraction = range > 0 ? (flux / divisor - min / divisor) / range : 0.5;
        const isFinite = Number.isFinite(flux);
        for (let channel = 0; channel < 3; channel++) {
          image.data[offset + channel] = isFinite
            ? low[channel] + fraction * (high[channel] - low[channel])
            : missing[channel];
        }
        image.data[offset + 3] = eligible[index] ? 255 : 25;
      }
    }
    context.putImageData(image, 0, 0);
  }, [height, max, min, pixels, width, apertureMask, eligible]);

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1.5">
      <ChartActions
        title="Pixels"
        description={caption}
        data={data}
        filters={filters}
        onFiltersChange={setFilters}
        matchingRows={matchingRows}
      />
      {matchingRows !== null ? (
        <p role="status" className="text-[0.625rem] text-muted-foreground">
          {matchingRows.length} matching pixels · filtered pixels are dimmed
        </p>
      ) : null}
      <ChartContainer
        config={config}
        className="relative min-h-0 aspect-auto min-w-0 flex-1 overflow-hidden"
      >
        <div className="absolute inset-0 flex min-h-0 min-w-0 flex-col gap-1.5">
          <div className="relative min-h-0 flex-1">
            <canvas
              ref={canvas}
              role="img"
              aria-label={`${caption}, ${width} by ${height} pixel flux image${interactive ? "" : ", aperture applied"}`}
              aria-description={
                interactive
                  ? "Click a pixel to select it, and click it again to clear it. Drag a box to select an area. Command-click toggles a pixel, and Command-drag adds an area. Use the arrow keys to move and Enter to select."
                  : "Hover or use the arrow keys to inspect pixels. Pixels outside the aperture have zero flux."
              }
              className={`absolute inset-0 size-full object-contain select-none [image-rendering:pixelated] focus-visible:outline-2 focus-visible:outline-ring ${interactive ? "touch-none cursor-crosshair" : ""}`}
              width={width}
              height={height}
              tabIndex={0}
              onFocus={(event) => {
                if (event.currentTarget.matches(":focus-visible")) {
                  setHoveredIndex((current) => current ?? 0);
                  onHoverPixel?.(hoveredIndex ?? 0);
                }
              }}
              onBlur={() => {
                setHoveredIndex(null);
                onHoverPixel?.(null);
              }}
              onKeyDown={(event) => {
                const index = hoveredIndex ?? 0;
                if (interactive && (event.key === "Enter" || event.key === " ")) {
                  event.preventDefault();
                  if (eligible[index]) onSelectPixels([index], event.metaKey ? "toggle" : "single");
                  return;
                }
                const next = movePixelCursor(index, event.key, width, height);
                if (next !== null) {
                  event.preventDefault();
                  setHoveredIndex(next);
                  onHoverPixel?.(next);
                }
              }}
              {...(interactive
                ? pointerHandlers
                : {
                    onPointerMove: (event: PointerEvent<HTMLCanvasElement>) => {
                      if (event.pointerType !== "touch")
                        setHoveredIndex(pixelAtPointer(event, width, height));
                    },
                    onPointerLeave: () => setHoveredIndex(null),
                  })}
            />
            <svg
              aria-hidden="true"
              viewBox={`0 0 ${width} ${height}`}
              className="pointer-events-none absolute inset-0 size-full"
            >
              <rect
                ref={preview}
                visibility="hidden"
                fill="var(--color-sky-400)"
                fillOpacity={0.24}
                stroke="var(--color-sky-400)"
                strokeDasharray="4 2"
                vectorEffect="non-scaling-stroke"
              />
              {interactive &&
                Array.from(selectedPixels)
                  .filter(([index]) => eligible[index])
                  .map(([index, color]) => (
                    <PixelOutline
                      key={index}
                      index={index}
                      width={width}
                      height={height}
                      color={color}
                    />
                  ))}
              {hoveredIndex !== null ? (
                <PixelOutline
                  index={hoveredIndex}
                  width={width}
                  height={height}
                  color="var(--foreground)"
                  hover
                />
              ) : null}
              {interactive && highlightedIndex !== null && highlightedIndex !== hoveredIndex ? (
                <PixelOutline
                  index={highlightedIndex}
                  width={width}
                  height={height}
                  color="var(--foreground)"
                  hover
                />
              ) : null}
            </svg>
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
    </div>
  );
}

interface PixelDrag {
  pointerId: number;
  startIndex: number;
  startX: number;
  startY: number;
  additive: boolean;
  moved: boolean;
}

function usePixelDrag(
  width: number,
  height: number,
  onSelectPixels: (indices: readonly number[], mode: PixelSelectionMode) => void,
  onHoverPixel?: (index: number | null) => void,
) {
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const drag = useRef<PixelDrag | null>(null);
  const preview = useRef<SVGRectElement>(null);

  function hover(index: number | null) {
    setHoveredIndex(index);
    onHoverPixel?.(index);
  }

  function beginDrag(event: PointerEvent<HTMLCanvasElement>) {
    if (event.button !== 0 || !event.isPrimary) return;
    const startIndex = pixelAtPointer(event, width, height);
    if (startIndex === null) return;
    drag.current = {
      pointerId: event.pointerId,
      startIndex,
      startX: event.clientX,
      startY: event.clientY,
      additive: event.metaKey,
      moved: false,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function clearDrag(event: PointerEvent<HTMLCanvasElement>) {
    if (drag.current?.pointerId !== event.pointerId) return;
    drag.current = null;
    preview.current?.setAttribute("visibility", "hidden");
  }

  function moveDrag(event: PointerEvent<HTMLCanvasElement>) {
    const active = drag.current;
    if (!active) {
      if (event.pointerType !== "touch") hover(pixelAtPointer(event, width, height));
      return;
    }
    if (active.pointerId !== event.pointerId || !isAreaDrag(event, active)) return;
    const index = pixelAtPointer(event, width, height, true);
    if (index === null) return;
    if (!active.moved) hover(null);
    active.moved = true;
    const { left, right, bottom, top } = pixelArea(active.startIndex, index, width);
    const box = preview.current;
    box?.setAttribute("x", String(left));
    box?.setAttribute("y", String(height - 1 - top));
    box?.setAttribute("width", String(right - left + 1));
    box?.setAttribute("height", String(top - bottom + 1));
    box?.setAttribute("visibility", "visible");
  }

  function finishDrag(event: PointerEvent<HTMLCanvasElement>) {
    const active = drag.current;
    if (active?.pointerId !== event.pointerId) return;
    clearDrag(event);
    const areaDrag = isAreaDrag(event, active);
    const index = pixelAtPointer(event, width, height, areaDrag);
    if (index === null) return;
    if (areaDrag) {
      const { left, right, bottom, top } = pixelArea(active.startIndex, index, width);
      const indices = [];
      for (let row = bottom; row <= top; row++) {
        for (let column = left; column <= right; column++) indices.push(row * width + column);
      }
      onSelectPixels(indices, active.additive ? "add" : "replace");
    } else {
      onSelectPixels([index], active.additive ? "toggle" : "single");
    }
    hover(pixelAtPointer(event, width, height));
  }

  return {
    hoveredIndex,
    setHoveredIndex,
    preview,
    pointerHandlers: {
      onPointerDown: beginDrag,
      onPointerMove: moveDrag,
      onPointerUp: finishDrag,
      onPointerCancel: clearDrag,
      onLostPointerCapture: clearDrag,
      onPointerLeave: () => hover(null),
    },
  };
}

function isAreaDrag(event: PointerEvent<HTMLCanvasElement>, drag: PixelDrag) {
  return drag.moved || Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) >= 4;
}

function pixelArea(first: number, last: number, width: number) {
  const start = pixelCoordinates(first, width);
  const end = pixelCoordinates(last, width);
  return {
    left: Math.min(start.column, end.column),
    right: Math.max(start.column, end.column),
    bottom: Math.min(start.row, end.row),
    top: Math.max(start.row, end.row),
  };
}

function PixelOutline({
  index,
  width,
  height,
  color,
  hover = false,
}: {
  index: number;
  width: number;
  height: number;
  color: string;
  hover?: boolean;
}) {
  const { column, row } = pixelCoordinates(index, width);
  return (
    <rect
      x={column}
      y={height - 1 - row}
      width={1}
      height={1}
      fill="none"
      stroke={color}
      strokeWidth={hover ? 1.5 : 2.5}
      strokeDasharray={hover ? "3 2" : undefined}
      vectorEffect="non-scaling-stroke"
    />
  );
}

function movePixelCursor(index: number, key: string, width: number, height: number) {
  const { column, row } = pixelCoordinates(index, width);
  switch (key) {
    case "ArrowLeft":
      return column > 0 ? index - 1 : index;
    case "ArrowRight":
      return column < width - 1 ? index + 1 : index;
    case "ArrowDown":
      return row > 0 ? index - width : index;
    case "ArrowUp":
      return row < height - 1 ? index + width : index;
    default:
      return null;
  }
}

function pixelAtPointer(
  event: PointerEvent<HTMLCanvasElement>,
  width: number,
  height: number,
  clamp = false,
) {
  const bounds = event.currentTarget.getBoundingClientRect();
  // Match the centered, aspect-ratio-preserving fit used by the canvas and outline.
  const scale = Math.min(bounds.width / width, bounds.height / height);
  if (scale <= 0) return null;
  const left = bounds.left + (bounds.width - width * scale) / 2;
  const top = bounds.top + (bounds.height - height * scale) / 2;
  const column = Math.floor((event.clientX - left) / scale);
  const row = height - 1 - Math.floor((event.clientY - top) / scale);
  if (clamp) {
    const boundedColumn = Math.max(0, Math.min(width - 1, column));
    const boundedRow = Math.max(0, Math.min(height - 1, row));
    return boundedRow * width + boundedColumn;
  }
  return column >= 0 && column < width && row >= 0 && row < height ? row * width + column : null;
}

function pixelLabel(
  { column, row, flux }: { column: number; row: number; flux: number },
  unit: string | null,
) {
  const value = Number.isFinite(flux) ? `${flux}${unit ? ` ${unit}` : ""}` : "No data";
  return `(${column + 1}, ${row + 1}) · ${value}`;
}
