import { Focus, ZoomIn } from "lucide-react";
import { memo, useId, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { Button } from "@/components/ui/button";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { formatPlotNumber } from "./chart-format";

export interface Cadence {
  time: number;
  flux: number;
}

interface PlotSeries {
  id: string;
  color: string;
  points: Cadence[];
  line: boolean;
}

type Domain = [min: number, max: number];
type Frame = { x: number; y: number; width: number; height: number };

const initialDimension = { width: 820, height: 330 };
const plotConfig = {
  selection: { color: "var(--color-blue-500)" },
  cursor: { color: "var(--muted-foreground)" },
  grid: { color: "var(--studio-chart-grid)" },
} satisfies ChartConfig;

export function LightCurveChart({
  series,
  xLabel,
  yLabel,
}: {
  series: PlotSeries[];
  xLabel: string;
  yLabel: string;
}) {
  const [size, setSize] = useState(initialDimension);
  const [zoom, setZoom] = useState<Domain | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const selection = useRef<SVGRectElement>(null);
  const drag = useRef<{ pointerId: number; x: number } | null>(null);
  const frame = useMemo(() => {
    const x = size.width < 420 ? 58 : 72;
    return {
      x,
      y: 18,
      width: Math.max(1, size.width - x - 20),
      height: Math.max(1, size.height - 62),
    };
  }, [size]);

  const plot = useMemo(() => {
    let minTime = Infinity;
    let maxTime = -Infinity;
    let minFlux = Infinity;
    let maxFlux = -Infinity;
    const visible: PlotSeries[] = [];
    for (const item of series) {
      const points = zoom ? sliceRange(item.points, zoom) : item.points;
      if (item.points.length) {
        minTime = Math.min(minTime, item.points[0].time);
        maxTime = Math.max(maxTime, item.points[item.points.length - 1].time);
      }
      for (const { flux } of points) {
        minFlux = Math.min(minFlux, flux);
        maxFlux = Math.max(maxFlux, flux);
      }
      visible.push({ ...item, points });
    }
    const x: Domain = zoom ?? paddedDomain(minTime, maxTime, 0);
    const y = paddedDomain(minFlux, maxFlux, 0.09);
    return { visible, x, y, hasTimeRange: maxTime > minTime };
  }, [series, zoom]);

  const timeAt = (x: number) => plot.x[0] + ((x - frame.x) / frame.width) * (plot.x[1] - plot.x[0]);
  const nearest =
    hover === null
      ? []
      : plot.visible.flatMap(({ id, color, points }) => {
          if (!points.length) return [];
          const time = timeAt(hover);
          const right = Math.min(searchTime(points, time), points.length - 1);
          const left = Math.max(0, right - 1);
          const point =
            time - points[left].time <= points[right].time - time ? points[left] : points[right];
          return [{ id, color, point }];
        });
  const hasPoints = plot.visible.some((item) => item.points.length > 0);

  function pointerPosition(event: PointerEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * size.width;
    const y = ((event.clientY - rect.top) / rect.height) * size.height;
    return { x, y };
  }

  function plotX(x: number) {
    return Math.max(frame.x, Math.min(frame.x + frame.width, x));
  }

  function isInPlot({ x, y }: { x: number; y: number }) {
    return (
      x >= frame.x && x <= frame.x + frame.width && y >= frame.y && y <= frame.y + frame.height
    );
  }

  function clearDrag() {
    drag.current = null;
    selection.current?.setAttribute("width", "0");
  }

  function resetZoom() {
    clearDrag();
    setHover(null);
    setZoom(null);
  }

  function zoomTo(start: number, end: number) {
    const range: Domain = [timeAt(Math.min(start, end)), timeAt(Math.max(start, end))];
    if (
      range[0] < range[1] &&
      series.some(({ points }) => {
        const first = points[searchTime(points, range[0])];
        return first && first.time <= range[1];
      })
    ) {
      setZoom(range);
      setHover(null);
    }
  }

  function handlePointerMove(event: PointerEvent<SVGSVGElement>) {
    const position = pointerPosition(event);
    if (drag.current?.pointerId === event.pointerId) {
      const x = plotX(position.x);
      selection.current?.setAttribute("x", String(Math.min(drag.current.x, x)));
      selection.current?.setAttribute("width", String(Math.abs(drag.current.x - x)));
      return;
    }
    setHover(event.pointerType !== "touch" && isInPlot(position) ? position.x : null);
  }

  return (
    <figure className="space-y-2.5">
      <div className="flex min-h-7 flex-wrap items-center justify-between gap-x-3 gap-y-2">
        {nearest.length ? (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs tabular-nums">
            <span className="rounded-full border bg-muted px-2 py-0.5 text-muted-foreground">
              x = {formatPlotNumber(nearest[0].point.time)}
            </span>
            {nearest.map(({ id, color, point }) => (
              <span
                key={id}
                className="inline-flex items-center gap-1.5"
                title={`${id} at ${formatPlotNumber(point.time)}`}
              >
                <span
                  aria-hidden="true"
                  className="size-1.5 rounded-full"
                  style={{ backgroundColor: color }}
                />
                <span className="sr-only">{id} flux </span>
                {formatPlotNumber(point.flux)}
              </span>
            ))}
          </div>
        ) : (
          <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
            <ZoomIn aria-hidden="true" className="size-3.5" />
            Drag across plot to zoom · double-click to reset
          </span>
        )}
        <div className="ml-auto flex items-center gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="xs"
            disabled={!hasPoints || !plot.hasTimeRange}
            onClick={() => zoomTo(frame.x + frame.width / 4, frame.x + frame.width * 0.75)}
          >
            <ZoomIn aria-hidden="true" /> Zoom in
          </Button>
          {zoom ? (
            <Button type="button" variant="outline" size="xs" onClick={resetZoom}>
              <Focus aria-hidden="true" /> Reset zoom
            </Button>
          ) : null}
        </div>
      </div>
      <ChartContainer
        config={plotConfig}
        onChartResize={(width, height) => {
          if (width > 0 && height > 0) setSize({ width, height });
        }}
        initialDimension={initialDimension}
        className="aspect-auto h-[clamp(17rem,33vw,26rem)] w-full overflow-hidden rounded-2xl border bg-muted/35"
      >
        <svg
          role="img"
          aria-label={`Light curve, ${yLabel} over ${xLabel}`}
          viewBox={`0 0 ${size.width} ${size.height}`}
          width={size.width}
          height={size.height}
          className="block touch-pan-y cursor-crosshair select-none"
          onPointerDown={(event) => {
            const position = pointerPosition(event);
            if (event.button !== 0 || !event.isPrimary || !isInPlot(position) || !hasPoints) return;
            drag.current = { pointerId: event.pointerId, x: position.x };
            event.currentTarget.setPointerCapture(event.pointerId);
            setHover(null);
          }}
          onPointerMove={handlePointerMove}
          onPointerUp={(event) => {
            if (drag.current?.pointerId !== event.pointerId) return;
            const start = drag.current.x;
            const end = plotX(pointerPosition(event).x);
            clearDrag();
            if (Math.abs(start - end) >= 12) zoomTo(start, end);
          }}
          onPointerCancel={clearDrag}
          onLostPointerCapture={clearDrag}
          onPointerLeave={() => setHover(null)}
          onDoubleClick={resetZoom}
        >
          <PlotLayers plot={plot} frame={frame} xLabel={xLabel} yLabel={yLabel} />
          <rect
            x={frame.x}
            y={frame.y}
            width={frame.width}
            height={frame.height}
            fill="transparent"
          />
          <rect
            ref={selection}
            y={frame.y}
            width={0}
            height={frame.height}
            fill="var(--color-selection)"
            fillOpacity={0.16}
            stroke="var(--color-selection)"
            pointerEvents="none"
          />
          {hover !== null && hasPoints ? (
            <line
              x1={hover}
              x2={hover}
              y1={frame.y}
              y2={frame.y + frame.height}
              stroke="var(--color-cursor)"
              strokeDasharray="3 3"
              pointerEvents="none"
            />
          ) : null}
          {!hasPoints ? (
            <text
              x={frame.x + frame.width / 2}
              y={frame.y + frame.height / 2}
              textAnchor="middle"
              className="fill-muted-foreground text-xs"
            >
              No visible cadences
            </text>
          ) : null}
        </svg>
      </ChartContainer>
    </figure>
  );
}

const PlotLayers = memo(function PlotLayers({
  plot,
  frame,
  xLabel,
  yLabel,
}: {
  plot: { visible: PlotSeries[]; x: Domain; y: Domain };
  frame: Frame;
  xLabel: string;
  yLabel: string;
}) {
  const clipId = useId();
  const xStep = (plot.x[1] - plot.x[0]) / (frame.width < 440 ? 3 : 5);
  const yStep = (plot.y[1] - plot.y[0]) / 4;
  const xTicks = ticks(plot.x, frame.width < 440 ? 4 : 6);
  const yTicks = ticks(plot.y, 5);
  const toX = (value: number) =>
    frame.x + ((value - plot.x[0]) / (plot.x[1] - plot.x[0])) * frame.width;
  const toY = (value: number) =>
    frame.y + (1 - (value - plot.y[0]) / (plot.y[1] - plot.y[0])) * frame.height;
  const bottom = frame.y + frame.height;

  return (
    <>
      <defs>
        <clipPath id={clipId}>
          <rect x={frame.x} y={frame.y} width={frame.width} height={frame.height} />
        </clipPath>
      </defs>
      <g className="fill-muted-foreground font-mono text-[10px]">
        {yTicks.map((tick, index) => (
          <g key={index}>
            <line
              x1={frame.x}
              x2={frame.x + frame.width}
              y1={toY(tick)}
              y2={toY(tick)}
              stroke="var(--color-grid)"
              strokeDasharray="3 3"
            />
            <text x={frame.x - 7} y={toY(tick)} textAnchor="end" dominantBaseline="middle">
              {formatPlotNumber(tick, yStep)}
            </text>
          </g>
        ))}
        {xTicks.map((tick, index) => (
          <g key={index}>
            <line
              x1={toX(tick)}
              x2={toX(tick)}
              y1={frame.y}
              y2={bottom}
              stroke="var(--color-grid)"
              strokeOpacity={0.65}
              strokeDasharray="3 3"
            />
            <text x={toX(tick)} y={bottom + 16} textAnchor="middle">
              {formatPlotNumber(tick, xStep)}
            </text>
          </g>
        ))}
      </g>
      <g clipPath={`url(#${clipId})`}>
        {plot.visible.map((item) => (
          <SeriesMarks key={item.id} series={item} toX={toX} toY={toY} />
        ))}
      </g>
      <rect
        x={frame.x}
        y={frame.y}
        width={frame.width}
        height={frame.height}
        fill="none"
        stroke="var(--color-grid)"
      />
      <g className="fill-muted-foreground text-[11px] font-medium">
        <text x={frame.x + frame.width / 2} y={bottom + 35} textAnchor="middle">
          {xLabel}
        </text>
        <text
          transform={`translate(13 ${frame.y + frame.height / 2}) rotate(-90)`}
          textAnchor="middle"
        >
          {yLabel}
        </text>
      </g>
    </>
  );
});

function paddedDomain(min: number, max: number, padding: number): Domain {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  const margin = max === min ? Math.max(Math.abs(min) * 0.005, 0.001) : (max - min) * padding;
  return [min - margin, max + margin];
}

function ticks([min, max]: Domain, count: number) {
  return Array.from({ length: count }, (_, index) => min + ((max - min) * index) / (count - 1));
}

function searchTime(points: Cadence[], value: number, after = false) {
  let start = 0;
  let end = points.length;
  while (start < end) {
    const middle = Math.floor((start + end) / 2);
    if (points[middle].time < value || (after && points[middle].time === value)) start = middle + 1;
    else end = middle;
  }
  return start;
}

function sliceRange(points: Cadence[], [start, end]: Domain) {
  return points.slice(searchTime(points, start), searchTime(points, end, true));
}

function SeriesMarks({
  series,
  toX,
  toY,
}: {
  series: PlotSeries;
  toX: (time: number) => number;
  toY: (flux: number) => number;
}) {
  const { points, line, color } = series;
  if (!points.length) return null;
  const scatter = (items: Cadence[]) =>
    items
      .map(({ time, flux }) => {
        const x = toX(time).toFixed(1);
        const y = toY(flux).toFixed(1);
        return `M${x},${y}m-1.5,0a1.5,1.5 0 1 0 3,0a1.5,1.5 0 1 0 -3,0`;
      })
      .join("");

  if (!line || points.length === 1) {
    return <path d={scatter(sampleExtrema(points, 2400))} fill={color} opacity={0.7} />;
  }

  const gap = cadenceGap(points);
  const segments: string[] = [];
  const isolated: Cadence[] = [];
  let start = 0;
  for (let end = 1; end <= points.length; end++) {
    if (end < points.length && points[end].time - points[end - 1].time <= gap) continue;
    const length = end - start;
    if (length === 1) isolated.push(points[start]);
    else {
      const segment = points.slice(start, end);
      const limit = Math.max(4, Math.ceil((2400 * length) / points.length));
      segments.push(
        sampleExtrema(segment, limit)
          .map(
            ({ time, flux }, index) =>
              `${index ? "L" : "M"}${toX(time).toFixed(1)},${toY(flux).toFixed(1)}`,
          )
          .join(""),
      );
    }
    start = end;
  }

  return (
    <>
      <path
        d={segments.join("")}
        fill="none"
        stroke={color}
        strokeWidth={1.4}
        strokeLinejoin="round"
        strokeLinecap="round"
        opacity={0.95}
      />
      <path d={scatter(sampleExtrema(isolated, 2400))} fill={color} opacity={0.8} />
    </>
  );
}

function cadenceGap(points: Cadence[]) {
  const stride = Math.max(1, Math.floor((points.length - 1) / 512));
  const steps: number[] = [];
  for (let index = 1; index < points.length; index += stride) {
    const step = points[index].time - points[index - 1].time;
    if (step > 0) steps.push(step);
  }
  steps.sort((a, b) => a - b);
  return (steps[Math.floor(steps.length / 2)] ?? Infinity) * 8;
}

function sampleExtrema(points: Cadence[], limit: number) {
  if (points.length <= limit) return points;
  const sampled = [points[0]];
  const bucketCount = Math.floor((limit - 2) / 2);
  const interior = points.length - 2;
  for (let bucket = 0; bucket < bucketCount; bucket++) {
    const start = 1 + Math.floor((bucket * interior) / bucketCount);
    const end = 1 + Math.floor(((bucket + 1) * interior) / bucketCount);
    let low = start;
    let high = start;
    for (let index = start + 1; index < end; index++) {
      if (points[index].flux < points[low].flux) low = index;
      if (points[index].flux > points[high].flux) high = index;
    }
    sampled.push(points[Math.min(low, high)]);
    if (low !== high) sampled.push(points[Math.max(low, high)]);
  }
  sampled.push(points[points.length - 1]);
  return sampled;
}
