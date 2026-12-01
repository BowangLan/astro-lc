import { Fragment, useId, useMemo, useState } from "react";
import type { KeyboardEvent, MouseEvent, PointerEvent } from "react";
import {
  CartesianGrid,
  ComposedChart,
  ErrorBar,
  Line,
  ReferenceDot,
  ReferenceLine,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  ZIndexLayer,
  usePlotArea,
  useXAxisInverseScale,
  useYAxisInverseScale,
} from "recharts";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import { analysisChartPoints } from "../model/analysis-chart-data";
import { analysisPointIndexForKey, nearestAnalysisPoint } from "../model/analysis-chart-selection";
import { chartAxisDomain, matchingChartRows } from "../model/chart-data";
import type { ChartDataColumn } from "../model/chart-data";
import { numericChartData } from "../model/chart-data-adapters";
import { formatPlotNumber } from "../model/chart-format";
import type { AnalysisChartMode } from "../model/period-analysis";
import { useStudioDebugChart } from "../hooks/use-studio-debug-record";

export interface AnalysisChartMarker {
  index: number;
  label: string;
  color: string;
  showLine?: boolean;
}

/** Recharts owns layout in CSS pixels; selection uses the unsampled source rows. */
export function AnalysisChart({
  x: sourceX,
  y: sourceY,
  yError,
  title = "Chart",
  extraColumns,
  xLabel,
  yLabel,
  mode,
  markers = [],
  selectedIndex,
  onSelect,
  pickMode = "x",
  describePoint,
  selectionHelp = "Click a point to select. Arrow keys step; Home and End jump to the first and last point.",
  onClearSelection,
  selectedLabel = "Selected",
  clearSelectionAnnouncement = "Selection cleared.",
}: {
  title?: string;
  extraColumns?: readonly ChartDataColumn[];
  x: Float64Array;
  y: Float64Array;
  yError?: Float64Array;
  xLabel: string;
  yLabel: string;
  mode: AnalysisChartMode;
  markers?: readonly AnalysisChartMarker[];
  selectedIndex?: number | null;
  onSelect?: (index: number) => void;
  pickMode?: "x" | "point";
  describePoint?: (index: number) => string;
  selectionHelp?: string;
  onClearSelection?: () => void;
  selectedLabel?: string;
  clearSelectionAnnouncement?: string;
}) {
  const { filters, setFilters } = useChartFilters(`${xLabel}:${yLabel}`);
  const [dimension, setDimension] = useState({ width: 500, height: 0 });
  const { width, height } = dimension;
  // Keep the source identity with hover state so recomputation cannot show a stale sample.
  const [hover, setHover] = useState<{ x: Float64Array; y: Float64Array; index: number } | null>(
    null,
  );
  const [announcement, setAnnouncement] = useState("");
  const helpId = useId();
  const readoutId = useId();
  const data = useMemo(
    () => numericChartData(sourceX, sourceY, xLabel, yLabel, extraColumns),
    [sourceX, sourceY, xLabel, yLabel, extraColumns],
  );
  const rows = useMemo(() => matchingChartRows(data, filters), [data, filters]);
  const { x, y, sourceToVisible } = useMemo(
    () => ({
      x: rows ? Float64Array.from(rows, (row) => sourceX[row]) : sourceX,
      y: rows ? Float64Array.from(rows, (row) => sourceY[row]) : sourceY,
      sourceToVisible: rows ? new Map(rows.map((row, index) => [row, index])) : null,
    }),
    [sourceX, sourceY, rows],
  );
  const xDomain = useMemo(() => chartAxisDomain(x, filters.x), [x, filters.x]);
  const yDomain = useMemo(() => {
    if (!yError) return chartAxisDomain(y, filters.y, 0.08);
    const bounds = Float64Array.from({ length: y.length * 2 }, (_, i) => {
      const index = Math.floor(i / 2);
      const error = yError[rows?.[index] ?? index];
      return y[index] + (i % 2 ? 1 : -1) * (Number.isFinite(error) ? error : 0);
    });
    return chartAxisDomain(bounds, filters.y, 0.08);
  }, [y, yError, rows, filters.y]);
  const points = useMemo(() => {
    const sampled = analysisChartPoints(x, y, rows, width, mode);
    const visible = mode === "scatter" ? sampled.filter((point) => point.y !== null) : sampled;
    return yError
      ? visible.map((point) => ({
          ...point,
          error: Number.isFinite(yError[rows?.[point.index] ?? point.index])
            ? yError[rows?.[point.index] ?? point.index]
            : 0,
        }))
      : visible;
  }, [x, y, yError, rows, width, mode]);
  const config = useMemo(
    () => ({ y: { label: yLabel, color: "var(--color-sky-400)" } }) satisfies ChartConfig,
    [yLabel],
  );
  useStudioDebugChart({
    title,
    mode,
    width,
    height,
    sourceX,
    sourceY,
    yError,
    x,
    y,
    rows,
    points,
    filters,
    xDomain,
    yDomain,
  });
  const visibleSelectedIndex =
    selectedIndex == null
      ? null
      : sourceToVisible
        ? (sourceToVisible.get(selectedIndex) ?? null)
        : selectedIndex >= 0 && selectedIndex < x.length
          ? selectedIndex
          : null;
  const hoverIndex = hover?.x === x && hover.y === y ? hover.index : null;
  const readout = hoverIndex ?? visibleSelectedIndex;
  const visibleMarkers = markers.flatMap((marker) => {
    const index = sourceToVisible ? sourceToVisible.get(marker.index) : marker.index;
    return index === undefined || !Number.isFinite(x[index]) || !Number.isFinite(y[index])
      ? []
      : [{ ...marker, index }];
  });

  function pointReadout(index: number) {
    const coordinates = `${xLabel}: ${x[index].toPrecision(9)} · ${yLabel}: ${y[index].toPrecision(6)}`;
    const details = describePoint?.(rows?.[index] ?? index);
    return details ? `${coordinates} · ${details}` : coordinates;
  }

  function selectVisible(index: number) {
    onSelect?.(rows?.[index] ?? index);
    setAnnouncement(`${selectedLabel} · ${pointReadout(index)}`);
  }

  function hoverVisible(index: number | null) {
    setHover((previous) => {
      if (index === null) return null;
      return previous?.x === x && previous.y === y && previous.index === index
        ? previous
        : { x, y, index };
    });
  }

  function keyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (!onSelect) return;
    if (event.key === "Escape" && onClearSelection) {
      event.preventDefault();
      setHover(null);
      setAnnouncement(clearSelectionAnnouncement);
      onClearSelection();
      return;
    }
    const index = analysisPointIndexForKey(event.key, visibleSelectedIndex, x.length);
    if (index !== null) {
      event.preventDefault();
      setHover(null);
      selectVisible(index);
    }
  }

  return (
    <div className="group flex min-h-0 min-w-0 flex-1 flex-col gap-1">
      <ChartActions
        title={title}
        data={data}
        filters={filters}
        onFiltersChange={(next) => {
          setHover(null);
          setFilters(next);
        }}
        matchingRows={rows}
      />
      <p id={helpId} className="sr-only">
        {onSelect ? selectionHelp : "Hover to inspect."}
      </p>
      <div className="relative flex min-h-44 min-w-0 flex-1">
        <ChartContainer
          config={config}
          className="min-h-44 w-full min-w-0 flex-1 aspect-auto outline-ring focus-visible:outline-2 focus-visible:-outline-offset-2"
          onChartResize={(width, height) =>
            setDimension((previous) =>
              previous.width === width && previous.height === height ? previous : { width, height },
            )
          }
          role="group"
          aria-label={`${title}: ${yLabel} against ${xLabel}`}
          aria-describedby={`${helpId} ${readoutId}`}
          tabIndex={onSelect ? 0 : undefined}
          onKeyDown={keyDown}
          onPointerLeave={() => setHover(null)}
          onBlur={() => setHover(null)}
        >
          <ComposedChart
            data={points}
            margin={{ top: 12, right: 20, bottom: 4, left: 6 }}
            // Our keyboard handling navigates full-resolution rows, including undrawn samples.
            accessibilityLayer={false}
          >
            <CartesianGrid vertical={false} />
            <XAxis
              dataKey="x"
              type="number"
              domain={xDomain}
              allowDataOverflow
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              minTickGap={32}
              tick={{ fontSize: 11 }}
              tickFormatter={(value: number) => formatPlotNumber(value)}
              height={44}
              label={{
                value: xLabel,
                position: "insideBottom",
                offset: 0,
                fontSize: 11,
                fill: "var(--muted-foreground)",
              }}
            />
            <YAxis
              dataKey="y"
              type="number"
              domain={yDomain}
              allowDataOverflow
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              tick={{ fontSize: 11 }}
              tickFormatter={(value: number) => formatPlotNumber(value)}
              width={80}
              label={{
                value: yLabel,
                angle: -90,
                position: "insideLeft",
                offset: 0,
                fontSize: 11,
                fill: "var(--muted-foreground)",
                style: { textAnchor: "middle" },
              }}
            />
            <ChartTooltip
              active={hoverIndex !== null}
              cursor={false}
              filterNull={false}
              isAnimationActive={false}
              content={() =>
                hoverIndex === null ? null : (
                  <ChartTooltipContent
                    active
                    labelFormatter={() => `${xLabel}: ${x[hoverIndex].toPrecision(9)}`}
                    payload={[
                      {
                        graphicalItemId: "analysis",
                        dataKey: "y",
                        name: "y",
                        value: y[hoverIndex],
                        color: "var(--color-y)",
                      },
                    ]}
                    formatter={(value) => (
                      <div className="grid gap-1.5">
                        <div className="flex items-center justify-between gap-4">
                          <span className="text-muted-foreground">{yLabel}</span>
                          <span className="font-mono tabular-nums">
                            {Number(value).toPrecision(6)}
                          </span>
                        </div>
                        {describePoint ? (
                          <span className="text-muted-foreground">
                            {describePoint(rows?.[hoverIndex] ?? hoverIndex)}
                          </span>
                        ) : null}
                      </div>
                    )}
                  />
                )
              }
            />
            {mode === "line" ? (
              <Line
                dataKey="y"
                type="linear"
                stroke="var(--color-y)"
                strokeWidth={1.25}
                dot={false}
                activeDot={false}
                connectNulls={false}
                isAnimationActive={false}
              >
                {yError ? (
                  <ErrorBar
                    dataKey="error"
                    direction="y"
                    width={0}
                    strokeWidth={0.6}
                    stroke="var(--color-y)"
                  />
                ) : null}
              </Line>
            ) : (
              <>
                <ZAxis range={yError ? [2, 2] : [10, 10]} />
                <Scatter
                  dataKey="y"
                  name="y"
                  fill="var(--color-y)"
                  fillOpacity={0.7}
                  activeShape={false}
                  isAnimationActive={false}
                >
                  {yError ? (
                    <ErrorBar
                      dataKey="error"
                      direction="y"
                      width={0}
                      strokeWidth={0.6}
                      stroke="var(--color-y)"
                    />
                  ) : null}
                </Scatter>
              </>
            )}
            {visibleMarkers.map((marker) => (
              <Fragment key={marker.label}>
                {marker.showLine !== false ? (
                  <ReferenceLine x={x[marker.index]} stroke={marker.color} strokeDasharray="3 3" />
                ) : null}
                <ReferenceDot
                  x={x[marker.index]}
                  y={y[marker.index]}
                  r={4}
                  fill={marker.color}
                  stroke="var(--background)"
                  aria-label={`${marker.label}: ${pointReadout(marker.index)}`}
                />
              </Fragment>
            ))}
            {hoverIndex !== null ? (
              <ReferenceDot
                x={x[hoverIndex]}
                y={y[hoverIndex]}
                r={3}
                fill="var(--color-y)"
                stroke="var(--background)"
              />
            ) : null}
            <AnalysisChartInteraction
              x={x}
              y={y}
              xDomain={xDomain}
              yDomain={yDomain}
              pickMode={pickMode}
              onHover={hoverVisible}
              onSelect={onSelect ? selectVisible : undefined}
            />
          </ComposedChart>
        </ChartContainer>
        {!points.length ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-4 text-center text-xs text-muted-foreground">
            No points match these filters
          </div>
        ) : null}
      </div>
      <div
        id={readoutId}
        className="min-h-5 shrink-0 px-1 text-[0.6875rem] tabular-nums text-muted-foreground"
      >
        {readout !== null ? (
          `${hoverIndex !== null ? "Hover" : selectedLabel} · ${pointReadout(readout)}`
        ) : (
          <span className="hidden group-focus-within:inline">
            {onSelect ? selectionHelp : "Hover to inspect"}
          </span>
        )}
      </div>
      <span role="status" aria-atomic="true" className="sr-only">
        {announcement}
      </span>
    </div>
  );
}

/** Use Recharts' actual plot area and inverse scales instead of duplicating its axis layout. */
function AnalysisChartInteraction({
  x,
  y,
  xDomain,
  yDomain,
  pickMode,
  onHover,
  onSelect,
}: {
  x: Float64Array;
  y: Float64Array;
  xDomain: [number, number];
  yDomain: [number, number];
  pickMode: "x" | "point";
  onHover: (index: number | null) => void;
  onSelect?: (index: number) => void;
}) {
  const area = usePlotArea();
  const inverseX = useXAxisInverseScale();
  const inverseY = useYAxisInverseScale();
  if (!area || !inverseX || !inverseY || !x.length) return null;

  const indexAt = (event: PointerEvent<SVGRectElement> | MouseEvent<SVGRectElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const targetX = inverseX(area.x + ((event.clientX - rect.left) / rect.width) * area.width);
    const targetY = inverseY(area.y + ((event.clientY - rect.top) / rect.height) * area.height);
    if (typeof targetX !== "number" || typeof targetY !== "number") return null;
    if (pickMode === "point") {
      return nearestAnalysisPoint(
        x,
        y,
        targetX,
        targetY,
        area.width / (xDomain[1] - xDomain[0]),
        area.height / (yDomain[1] - yDomain[0]),
      );
    }
    let low = 0;
    let high = x.length - 1;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (x[middle] < targetX) low = middle + 1;
      else high = middle;
    }
    return low > 0 && targetX - x[low - 1] < x[low] - targetX ? low - 1 : low;
  };

  return (
    <ZIndexLayer zIndex={1000}>
      <rect
        {...area}
        fill="transparent"
        className="touch-pan-y cursor-crosshair"
        onPointerMove={(event) => onHover(indexAt(event))}
        onPointerLeave={() => onHover(null)}
        onClick={(event) => {
          const index = indexAt(event);
          if (index !== null) onSelect?.(index);
        }}
      />
    </ZIndexLayer>
  );
}
