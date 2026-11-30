import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, MouseEvent, PointerEvent } from "react";
import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import { chartAxisDomain, matchingChartRows } from "../model/chart-data";
import { numericChartData } from "../model/chart-data-adapters";
import type { ChartDataColumn } from "../model/chart-data";
import { formatPlotNumber } from "../model/chart-format";
import type { AnalysisChartMode } from "../model/period-analysis";
import { analysisPointIndexForKey, nearestAnalysisPoint } from "../model/analysis-chart-selection";

export interface AnalysisChartMarker {
  index: number;
  label: string;
  color: string;
  showLine?: boolean;
}

/** Prop-driven numeric plot. Picking always resolves against full-resolution data. */
export function AnalysisChart({
  x: sourceX,
  y: sourceY,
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
  const visibleSelectedIndex =
    selectedIndex == null
      ? null
      : sourceToVisible
        ? (sourceToVisible.get(selectedIndex) ?? null)
        : selectedIndex;
  const visibleMarkers = sourceToVisible
    ? markers.flatMap((marker) => {
        const index = sourceToVisible.get(marker.index);
        return index === undefined ? [] : [{ ...marker, index }];
      })
    : markers;
  const selectVisible = (index: number) => onSelect?.(rows?.[index] ?? index);
  const helpId = useId();
  const readoutId = useId();
  const host = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(500);
  const [hover, setHover] = useState<number | null>(null);
  const [announcement, setAnnouncement] = useState("");
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const plot = useMemo(() => {
    const [xmin, xmax] = chartAxisDomain(x, filters.x);
    const [ymin, ymax] = chartAxisDomain(y, filters.y, 0.08);
    return { xmin, xmax, ymin, ymax };
  }, [x, y, filters]);
  const height = 210,
    left = 61,
    right = Math.max(left + 1, width - 16),
    top = 12,
    bottom = height - 47;
  const X = (value: number) =>
    left + ((value - plot.xmin) / (plot.xmax - plot.xmin)) * (right - left);
  const Y = (value: number) =>
    bottom - ((value - plot.ymin) / (plot.ymax - plot.ymin)) * (bottom - top);
  const marks = useMemo(() => {
    // Per-column extrema preserve narrow periodogram peaks, unlike uniform thinning.
    if (x.length <= 4000) return Array.from({ length: x.length }, (_, i) => i);
    const indices: number[] = [];
    const columns = Math.max(1, Math.floor(width * 2));
    let position = 0;
    for (let column = 0; column < columns && position < x.length; column++) {
      const end = plot.xmin + ((column + 1) / columns) * (plot.xmax - plot.xmin);
      let low = position,
        high = position;
      while (position < x.length && x[position] <= end) {
        if (y[position] < y[low]) low = position;
        if (y[position] > y[high]) high = position;
        position++;
      }
      indices.push(low, high);
    }
    return [...new Set([0, ...indices, x.length - 1])].sort((a, b) => a - b);
  }, [x, y, width, plot.xmin, plot.xmax]);
  const path = useMemo(
    () =>
      mode === "line"
        ? marks
            .filter((i) => Number.isFinite(y[i]))
            .map(
              (i, j) =>
                `${j && (!rows || rows[i] === rows[marks[j - 1]] + i - marks[j - 1]) ? "L" : "M"}${(left + ((x[i] - plot.xmin) / (plot.xmax - plot.xmin)) * (right - left)).toFixed(2)},${(bottom - ((y[i] - plot.ymin) / (plot.ymax - plot.ymin)) * (bottom - top)).toFixed(2)}`,
            )
            .join(" ")
        : "",
    [mode, marks, x, y, plot, right, bottom, rows],
  );
  function indexAt(event: PointerEvent<SVGSVGElement> | MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const px = ((event.clientX - rect.left) * width) / rect.width;
    const py = ((event.clientY - rect.top) * height) / rect.height;
    if (pickMode === "point") {
      const targetX = plot.xmin + ((px - left) / (right - left)) * (plot.xmax - plot.xmin);
      const targetY = plot.ymax - ((py - top) / (bottom - top)) * (plot.ymax - plot.ymin);
      return nearestAnalysisPoint(
        x,
        y,
        targetX,
        targetY,
        (right - left) / (plot.xmax - plot.xmin),
        (bottom - top) / (plot.ymax - plot.ymin),
      );
    }
    const value =
      plot.xmin + Math.max(0, Math.min(1, (px - left) / (right - left))) * (plot.xmax - plot.xmin);
    let lo = 0,
      hi = x.length - 1;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (x[mid] < value) lo = mid + 1;
      else hi = mid;
    }
    return lo > 0 && Math.abs(x[lo - 1] - value) < Math.abs(x[lo] - value) ? lo - 1 : lo;
  }
  function keyDown(event: KeyboardEvent<SVGSVGElement>) {
    if (!onSelect) return;
    if (event.key === "Escape" && onClearSelection) {
      event.preventDefault();
      setHover(null);
      setAnnouncement(clearSelectionAnnouncement);
      onClearSelection();
      return;
    }
    if (!x.length) return;
    const index = analysisPointIndexForKey(event.key, visibleSelectedIndex, x.length);
    if (index !== null) {
      event.preventDefault();
      setHover(null);
      setAnnouncement(`Selected · ${pointReadout(index)}`);
      selectVisible(index);
    }
  }
  function pointReadout(index: number) {
    const coordinates = `${xLabel}: ${x[index].toPrecision(9)} · ${yLabel}: ${y[index].toPrecision(6)}`;
    const details = describePoint?.(rows?.[index] ?? index);
    return details ? `${coordinates} · ${details}` : coordinates;
  }
  const readout = hover !== null && hover < x.length ? hover : visibleSelectedIndex;
  const clipId = useId();
  return (
    <div ref={host} className="group flex min-h-0 min-w-0 flex-1 flex-col">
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
      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        className="min-h-36 w-full flex-1 touch-pan-y outline-ring focus-visible:outline-2"
        role="img"
        aria-label={`${yLabel} against ${xLabel}`}
        aria-describedby={`${helpId} ${readoutId}`}
        tabIndex={onSelect ? 0 : undefined}
        onKeyDown={keyDown}
        onPointerMove={(event) => setHover(x.length ? indexAt(event) : null)}
        onPointerLeave={() => setHover(null)}
        onClick={(event) => {
          if (onSelect && x.length) {
            selectVisible(indexAt(event));
          }
        }}
      >
        <title>
          {yLabel} against {xLabel}
        </title>
        {[0, 0.5, 1].map((fraction) => {
          const value = plot.ymin + fraction * (plot.ymax - plot.ymin),
            position = Y(value);
          return (
            <g key={fraction}>
              <line
                x1={left}
                x2={right}
                y1={position}
                y2={position}
                stroke="var(--studio-chart-grid)"
              />
              <text
                x={left - 7}
                y={position + 3}
                textAnchor="end"
                fill="var(--muted-foreground)"
                fontSize={10}
              >
                {formatPlotNumber(value)}
              </text>
            </g>
          );
        })}
        {[0, 0.5, 1].map((fraction) => {
          const value = plot.xmin + fraction * (plot.xmax - plot.xmin);
          return (
            <text
              key={fraction}
              x={X(value)}
              y={bottom + 18}
              textAnchor="middle"
              fill="var(--muted-foreground)"
              fontSize={10}
            >
              {formatPlotNumber(value)}
            </text>
          );
        })}
        <defs>
          <clipPath id={clipId}>
            <rect x={left} y={top} width={right - left} height={bottom - top} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId})`}>
          {mode === "line" ? (
            <path d={path} fill="none" stroke="var(--color-sky-400)" strokeWidth={1.2} />
          ) : (
            marks.map((i) => (
              <circle
                key={i}
                cx={X(x[i])}
                cy={Y(y[i])}
                r={1.7}
                fill="var(--color-sky-400)"
                fillOpacity={0.7}
              />
            ))
          )}
          {visibleMarkers
            .filter((marker) => marker.index >= 0 && marker.index < x.length)
            .map((marker) => (
              <g key={marker.label}>
                {marker.showLine !== false ? (
                  <line
                    x1={X(x[marker.index])}
                    x2={X(x[marker.index])}
                    y1={top}
                    y2={bottom}
                    stroke={marker.color}
                    strokeDasharray="3 3"
                  />
                ) : null}
                <circle cx={X(x[marker.index])} cy={Y(y[marker.index])} r={4} fill={marker.color}>
                  <title>
                    {marker.label}: {pointReadout(marker.index)}
                  </title>
                </circle>
              </g>
            ))}
        </g>
        {!x.length ? (
          <text
            x={(left + right) / 2}
            y={(top + bottom) / 2}
            textAnchor="middle"
            fill="var(--muted-foreground)"
            fontSize={11}
          >
            No points match these filters
          </text>
        ) : null}
        <text
          x={left + (right - left) / 2}
          y={height - 6}
          textAnchor="middle"
          fill="var(--muted-foreground)"
          fontSize={11}
        >
          {xLabel}
        </text>
        <text
          x={12}
          y={top + (bottom - top) / 2}
          transform={`rotate(-90 12 ${top + (bottom - top) / 2})`}
          textAnchor="middle"
          fill="var(--muted-foreground)"
          fontSize={10}
        >
          {yLabel}
        </text>
      </svg>
      <div
        id={readoutId}
        className="min-h-5 px-1 text-[0.6875rem] tabular-nums text-muted-foreground"
      >
        {readout !== null && readout !== undefined && readout < x.length ? (
          `${hover !== null ? "Hover" : selectedLabel} · ${pointReadout(readout)}`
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
