import { Focus, MoveHorizontal, ZoomIn } from "lucide-react";
import { memo, useId, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent } from "react";
import { Button } from "@/components/ui/button";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import {
  chartAxisDomain,
  hasAxisFilter,
  matchesAxisFilter,
  matchingChartRows,
} from "../model/chart-data";
import { cadenceChartData } from "../model/chart-data-adapters";
import { formatPlotNumber } from "../model/chart-format";
import type { Cadence } from "../model/layer-cadences";
import { CadenceReadout } from "./cadence-readout";
import { useCadenceReadout } from "../hooks/use-cadence-readout";
import { useStudioDebugLightCurve } from "../hooks/use-studio-debug-record";

interface PlotSeries {
  id: string;
  label?: string;
  color: string;
  points: Cadence[];
  line: boolean;
  breakAtMissing?: boolean;
}

interface Timeline {
  times: Float64Array;
  index: number | null;
  onSelect: (index: number | null) => void;
  idleLabel: string;
}

type Domain = [min: number, max: number];
type Point = { x: number; y: number };
type Frame = Point & { width: number; height: number };
type PlotDrag = { pointerId: number } & (
  | { kind: "scrub"; touchStart: Point | null }
  | { kind: "range"; startX: number }
);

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
  timeline,
}: {
  series: PlotSeries[];
  xLabel: string;
  yLabel: string;
  timeline: Timeline;
}) {
  const [size, setSize] = useState(initialDimension);
  const { filters, setFilters } = useChartFilters(`${xLabel}:${yLabel}`);
  const data = useMemo(() => cadenceChartData(series, xLabel, yLabel), [series, xLabel, yLabel]);
  const matchingRows = useMemo(() => matchingChartRows(data, filters), [data, filters]);
  const filteredSeries = useMemo(
    () =>
      !hasAxisFilter(filters.x) && !hasAxisFilter(filters.y)
        ? series
        : series.map((item) => ({
            ...item,
            points: item.points.filter(
              (point) =>
                matchesAxisFilter(point.time, filters.x) &&
                matchesAxisFilter(point.flux, filters.y),
            ),
          })),
    [series, filters],
  );
  const [zoom, setZoom] = useState<Domain | null>(null);
  const { times } = timeline;
  const cadence = useCadenceReadout(times, timeline.index, timeline.onSelect);
  const frame = useMemo(() => {
    const x = 72;
    const y = size.height < 180 ? 10 : 18;
    return {
      x,
      y,
      width: Math.max(1, size.width - x - 20),
      height: Math.max(1, size.height - y - 44),
    };
  }, [size]);

  const plot = useMemo(() => {
    const minTime = times[0] ?? Infinity;
    const maxTime = times.at(-1) ?? -Infinity;
    let minFlux = Infinity;
    let maxFlux = -Infinity;
    const visible: PlotSeries[] = [];
    for (const item of filteredSeries) {
      const points = zoom ? sliceRange(item.points, zoom) : item.points;
      for (const { flux } of points) {
        minFlux = Math.min(minFlux, flux);
        maxFlux = Math.max(maxFlux, flux);
      }
      visible.push({ ...item, points });
    }
    const filteredX = chartAxisDomain(times, filters.x);
    const x: Domain = zoom
      ? [Math.max(zoom[0], filteredX[0]), Math.min(zoom[1], filteredX[1])]
      : filteredX;
    const y = chartAxisDomain([minFlux, maxFlux], filters.y, 0.09);
    return { visible, x, y, hasTimeRange: maxTime > minTime };
  }, [filteredSeries, times, zoom, filters]);
  useStudioDebugLightCurve({
    width: size.width,
    height: size.height,
    filters,
    zoom,
    xDomain: plot.x,
    yDomain: plot.y,
    series: plot.visible,
  });

  const timeAt = (x: number) => plot.x[0] + ((x - frame.x) / frame.width) * (plot.x[1] - plot.x[0]);
  const eligibleIndices = useMemo(() => {
    const indices = new Set<number>();
    for (const item of plot.visible) for (const point of item.points) indices.add(point.index);
    return [...indices].sort((a, b) => a - b);
  }, [plot.visible]);
  const controls = timelineControls(timeline, xLabel, eligibleIndices);
  const { hover, clearHover, rangePreview, pointerHandlers } = usePlotGestures(
    size,
    frame,
    times.length ? (x) => controls.selectTime(timeAt(x)) : undefined,
    zoomToRange,
  );
  const readoutIndex = hover === null ? timeline.index : controls.nearestIndex(timeAt(hover));
  const readoutPoints =
    readoutIndex === null ? [] : pointsAtTime(plot.visible, times[readoutIndex], readoutIndex);
  const hasPoints = plot.visible.some((item) => item.points.length > 0);
  const selectedX =
    controls.visibleTime !== undefined
      ? frame.x + ((controls.visibleTime - plot.x[0]) / (plot.x[1] - plot.x[0])) * frame.width
      : null;

  function resetZoom() {
    clearHover();
    setZoom(null);
  }

  function zoomToRange(startX: number, endX: number) {
    const range: Domain = [timeAt(Math.min(startX, endX)), timeAt(Math.max(startX, endX))];
    if (range[0] < range[1] && times[searchTime(times, range[0])] <= range[1]) {
      setZoom(range);
      clearHover();
    }
  }

  return (
    <figure className="flex min-h-0 flex-1 flex-col gap-2">
      <ChartActions
        title="Light Curve"
        data={data}
        filters={filters}
        onFiltersChange={(next) => {
          clearHover();
          setZoom(null);
          setFilters(next);
        }}
        matchingRows={matchingRows}
      />
      <div className="flex min-h-7 shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-2">
        {readoutIndex !== null ? (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs tabular-nums">
            <CadenceReadout
              time={times[readoutIndex]}
              index={readoutIndex}
              showIndex
              onClear={
                timeline.index !== null
                  ? () => {
                      clearHover();
                      cadence.clear();
                    }
                  : undefined
              }
            />
            <div className="flex max-w-full items-center gap-3 overflow-x-auto">
              {readoutPoints.map(({ id, label, color, point }) => (
                <span
                  key={id}
                  className="inline-flex shrink-0 items-center gap-1.5"
                  title={`${label} at ${formatPlotNumber(point.time)}`}
                >
                  <span
                    aria-hidden="true"
                    className="size-1.5 rounded-full"
                    style={{ backgroundColor: color }}
                  />
                  <span className="sr-only">{label} flux </span>
                  {formatPlotNumber(point.flux)}
                </span>
              ))}
            </div>
          </div>
        ) : times.length ? (
          <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
            <MoveHorizontal aria-hidden="true" className="size-3.5" />
            Drag to scrub · ⌘-drag to zoom
          </span>
        ) : null}
        <div className="ml-auto flex items-center gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="xs"
            disabled={!plot.hasTimeRange || !hasPoints}
            onClick={() => zoomToRange(frame.x + frame.width / 4, frame.x + frame.width * 0.75)}
          >
            <ZoomIn aria-hidden="true" /> Zoom In
          </Button>
          {zoom ? (
            <Button type="button" variant="outline" size="xs" onClick={resetZoom}>
              <Focus aria-hidden="true" /> Reset Zoom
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
        className="min-h-0 aspect-auto w-full min-w-0 flex-1 overflow-hidden"
      >
        <svg
          {...(times.length
            ? controls.attributes
            : { role: "img", "aria-label": `Light curve, ${yLabel} over ${xLabel}` })}
          viewBox={`0 0 ${size.width} ${size.height}`}
          width={size.width}
          height={size.height}
          className="block touch-pan-y cursor-crosshair select-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring"
          {...pointerHandlers}
          onDoubleClick={(event) => {
            if (!event.metaKey) resetZoom();
          }}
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
            ref={rangePreview}
            y={frame.y}
            width={0}
            height={frame.height}
            fill="var(--color-selection)"
            fillOpacity={0.16}
            stroke="var(--color-selection)"
            visibility="hidden"
            pointerEvents="none"
          />
          {selectedX !== null ? (
            <g pointerEvents="none" stroke="var(--color-selection)">
              <line
                x1={selectedX}
                x2={selectedX}
                y1={frame.y}
                y2={frame.y + frame.height}
                strokeWidth={2}
              />
              <circle cx={selectedX} cy={frame.y} r={3} fill="var(--color-selection)" />
            </g>
          ) : null}
          {hover !== null && times.length ? (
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

function usePlotGestures(
  size: { width: number; height: number },
  frame: Frame,
  onScrub: ((x: number) => void) | undefined,
  onRange: (startX: number, endX: number) => void,
) {
  const [hover, setHover] = useState<number | null>(null);
  const drag = useRef<PlotDrag | null>(null);
  const rangePreview = useRef<SVGRectElement>(null);

  function pointerPosition(event: PointerEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * size.width,
      y: ((event.clientY - rect.top) / rect.height) * size.height,
    };
  }

  function clampX(x: number) {
    return Math.max(frame.x, Math.min(frame.x + frame.width, x));
  }

  function isInPlot({ x, y }: Point) {
    return (
      x >= frame.x && x <= frame.x + frame.width && y >= frame.y && y <= frame.y + frame.height
    );
  }

  function clearHover() {
    setHover(null);
  }

  function clearDrag(event: PointerEvent<SVGSVGElement>) {
    if (drag.current?.pointerId !== event.pointerId) return;
    drag.current = null;
    rangePreview.current?.setAttribute("visibility", "hidden");
  }

  function beginDrag(event: PointerEvent<SVGSVGElement>) {
    if (!onScrub || event.button !== 0 || !event.isPrimary) return;
    const position = pointerPosition(event);
    if (!isInPlot(position)) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    clearHover();
    if (event.metaKey) {
      drag.current = { kind: "range", pointerId: event.pointerId, startX: position.x };
      return;
    }
    const touchStart = event.pointerType === "touch" ? position : null;
    drag.current = { kind: "scrub", pointerId: event.pointerId, touchStart };
    if (!touchStart) onScrub(position.x);
  }

  function moveDrag(event: PointerEvent<SVGSVGElement>) {
    const position = pointerPosition(event);
    const active = drag.current;
    if (!active) {
      setHover(event.pointerType !== "touch" && isInPlot(position) ? position.x : null);
      return;
    }
    if (active.pointerId !== event.pointerId) return;
    const x = clampX(position.x);
    if (active.kind === "range") {
      const preview = rangePreview.current;
      preview?.setAttribute("x", String(Math.min(active.startX, x)));
      preview?.setAttribute("width", String(Math.abs(active.startX - x)));
      preview?.setAttribute("visibility", "visible");
      return;
    }
    if (active.touchStart) {
      const horizontal = Math.abs(position.x - active.touchStart.x);
      const vertical = Math.abs(position.y - active.touchStart.y);
      if (horizontal < 5 || horizontal < vertical) return;
      active.touchStart = null;
    }
    onScrub?.(x);
  }

  function finishDrag(event: PointerEvent<SVGSVGElement>) {
    const active = drag.current;
    if (active?.pointerId !== event.pointerId) return;
    clearDrag(event);
    const position = pointerPosition(event);
    const x = clampX(position.x);
    if (active.kind === "range") {
      if (Math.abs(x - active.startX) >= 5) onRange(active.startX, x);
      return;
    }
    if (active.touchStart && Math.abs(position.y - active.touchStart.y) > 5) return;
    onScrub?.(x);
  }

  return {
    hover,
    clearHover,
    rangePreview,
    pointerHandlers: {
      onPointerDown: beginDrag,
      onPointerMove: moveDrag,
      onPointerUp: finishDrag,
      onPointerCancel: clearDrag,
      onLostPointerCapture: clearDrag,
      onPointerLeave: clearHover,
    },
  };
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
  const yTickCount = frame.height < 110 ? 3 : 5;
  const yStep = (plot.y[1] - plot.y[0]) / (yTickCount - 1);
  const xTicks = ticks(plot.x, frame.width < 440 ? 4 : 6);
  const yTicks = ticks(plot.y, yTickCount);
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

function pointsAtTime(series: PlotSeries[], time: number, index: number) {
  return series.flatMap(({ id, label, color, points }) => {
    for (let item = searchTime(points, time); points[item]?.time === time; item++) {
      const point = points[item];
      if (point.index === index) return [{ id, label: label ?? id, color, point }];
    }
    return [];
  });
}

function timelineControls(
  { times, index, onSelect, idleLabel }: Timeline,
  label: string,
  eligibleIndices: readonly number[],
) {
  const visible = eligibleIndices;
  const first = 0;
  const last = visible.length - 1;
  const position = index === null ? -1 : visible.indexOf(index);
  const clamp = (position: number) => Math.max(first, Math.min(last, position));
  const selectedTime = index === null ? undefined : times[index];

  function nearestIndex(time: number) {
    if (first > last) return null;
    let lo = first,
      hi = last;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (times[visible[mid]] < time) lo = mid + 1;
      else hi = mid;
    }
    const right = lo;
    const left = Math.max(first, right - 1);
    return time - times[visible[left]] <= times[visible[right]] - time
      ? visible[left]
      : visible[right];
  }

  function onKeyDown(event: KeyboardEvent<SVGSVGElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      onSelect(null);
      return;
    }
    if (first > last) return;
    let next: number | null;
    switch (event.key) {
      case "Home":
        next = visible[first];
        break;
      case "End":
        next = visible[last];
        break;
      case "ArrowLeft":
      case "ArrowDown":
        next = visible[clamp(position - 1)];
        break;
      case "ArrowRight":
      case "ArrowUp":
        next = visible[clamp(position + 1)];
        break;
      default:
        return;
    }
    event.preventDefault();
    onSelect(next);
  }

  return {
    nearestIndex,
    selectTime(time: number) {
      const next = nearestIndex(time);
      if (next !== null) onSelect(next);
    },
    visibleTime: selectedTime !== undefined && position >= 0 ? selectedTime : undefined,
    attributes: {
      role: "slider",
      "aria-label": `Cadence timeline, ${label}`,
      "aria-valuemin": 0,
      "aria-valuemax": times.length,
      "aria-valuenow": (index ?? -1) + 1,
      "aria-valuetext":
        selectedTime === undefined ? idleLabel : `${label}, ${selectedTime}, index ${index}`,
      tabIndex: 0,
      onKeyDown,
    },
  };
}

function ticks([min, max]: Domain, count: number) {
  return Array.from({ length: count }, (_, index) => min + ((max - min) * index) / (count - 1));
}

function searchTime(points: Cadence[] | Float64Array, value: number, after = false) {
  let start = 0;
  let end = points.length;
  while (start < end) {
    const middle = Math.floor((start + end) / 2);
    const point = points[middle];
    const time = typeof point === "number" ? point : point.time;
    if (time < value || (after && time === value)) start = middle + 1;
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
  const { points, line, color, breakAtMissing } = series;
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
    if (
      end < points.length &&
      points[end].time - points[end - 1].time <= gap &&
      (!breakAtMissing || points[end].index === points[end - 1].index + 1)
    )
      continue;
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
