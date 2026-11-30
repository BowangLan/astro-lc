import { useMemo } from "react";
import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import { matchingChartRows } from "../model/chart-data";
import { brightnessChartData } from "../model/chart-data-adapters";
import { pixelCoordinates } from "../model/pixel-selection";

const format = new Intl.NumberFormat("en", { maximumSignificantDigits: 4 });

/** Bars represent the same spatial pixels as the median image, sorted by brightness. */
export function PixelBrightnessChart({
  values,
  width,
  unit,
  selected,
  cutoff,
  hovered,
  onHover,
  onToggle,
}: {
  values: Float64Array;
  width: number;
  unit: string | null;
  selected: ReadonlySet<number>;
  cutoff: number;
  hovered: number | null;
  onHover: (index: number | null) => void;
  onToggle: (index: number) => void;
}) {
  const data = useMemo(
    () =>
      Array.from(values, (value, index) => ({ value, index }))
        .filter(({ value }) => Number.isFinite(value))
        .sort((a, b) => a.value - b.value || a.index - b.index),
    [values],
  );
  const { filters, setFilters } = useChartFilters(unit ?? "Flux");
  const chartData = useMemo(() => brightnessChartData(data, width, unit), [data, unit, width]);
  const matchingRows = useMemo(() => matchingChartRows(chartData, filters), [chartData, filters]);
  const visible = useMemo(
    () => (matchingRows ? matchingRows.map((row) => data[row]) : data),
    [data, matchingRows],
  );
  const min = Math.min(0, visible[0]?.value ?? 0);
  const max = Math.max(0, visible.at(-1)?.value ?? 0);
  const range = max - min || 1;
  const y = (value: number) => 90 - ((value - min) / range) * 80;
  const zero = y(0);
  const barWidth = 1000 / Math.max(1, visible.length);
  const cutoffVisible = Number.isFinite(cutoff) && cutoff >= min && cutoff <= max;
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1">
      <ChartActions
        title="Pixel Brightness"
        data={chartData}
        filters={filters}
        onFiltersChange={setFilters}
        matchingRows={matchingRows}
      />
      {!visible.length ? (
        <p role="status" className="text-xs text-muted-foreground">
          No pixels match these filters.
        </p>
      ) : null}
      <span className="text-[0.625rem] text-muted-foreground">
        Median pixel brightness{unit ? ` (${unit})` : ""} · sorted
      </span>
      <svg
        viewBox="0 0 1000 100"
        preserveAspectRatio="none"
        role="group"
        aria-label="Median pixel brightness, sorted from lowest to highest"
        className="min-h-12 w-full min-w-0 flex-1 overflow-visible"
      >
        <line
          x1="0"
          x2="1000"
          y1={zero}
          y2={zero}
          stroke="var(--border)"
          vectorEffect="non-scaling-stroke"
        />
        {visible.map(({ value, index }, i) => {
          const { column, row } = pixelCoordinates(index, width);
          const top = y(Math.max(0, value));
          const bottom = y(Math.min(0, value));
          return (
            <rect
              key={index}
              x={i * barWidth}
              y={top}
              width={Math.max(1, barWidth - 1)}
              height={Math.max(1, bottom - top)}
              fill={selected.has(index) ? "var(--color-sky-400)" : "var(--muted-foreground)"}
              fillOpacity={hovered === index ? 1 : selected.has(index) ? 0.85 : 0.45}
              stroke={hovered === index ? "var(--foreground)" : "none"}
              vectorEffect="non-scaling-stroke"
              role="button"
              tabIndex={0}
              aria-label={`Pixel ${column + 1}, ${row + 1}, ${format.format(value)}${unit ? ` ${unit}` : ""}, ${selected.has(index) ? "selected" : "not selected"}`}
              aria-pressed={selected.has(index)}
              onPointerEnter={() => onHover(index)}
              onPointerLeave={() => onHover(null)}
              onFocus={() => onHover(index)}
              onBlur={() => onHover(null)}
              onClick={() => onToggle(index)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onToggle(index);
                }
              }}
            >
              <title>{`Pixel (${column + 1}, ${row + 1}): ${format.format(value)}${unit ? ` ${unit}` : ""}`}</title>
            </rect>
          );
        })}
        {cutoffVisible ? (
          <line
            x1="0"
            x2="1000"
            y1={y(cutoff)}
            y2={y(cutoff)}
            stroke="var(--foreground)"
            strokeDasharray="4 3"
            vectorEffect="non-scaling-stroke"
            pointerEvents="none"
          />
        ) : null}
      </svg>
      <div className="flex justify-between gap-2 text-[0.625rem] text-muted-foreground tabular-nums">
        <span>{format.format(visible[0]?.value ?? 0)}</span>
        <span>{format.format(visible.at(-1)?.value ?? 0)}</span>
      </div>
    </div>
  );
}
