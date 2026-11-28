import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Label as AxisLabel, XAxis, YAxis } from "recharts";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { FitsObservation } from "./fits";
import { formatPlotNumber } from "./chart-format";
import { LightCurveChart } from "./light-curve-chart";
import type { Cadence } from "./light-curve-chart";

const countFormat = new Intl.NumberFormat("en");
const distributionConfig = {
  count: { label: "Cadences", color: "var(--color-blue-400)" },
} satisfies ChartConfig;
const axisTick = { fill: "var(--muted-foreground)", fontFamily: "var(--font-mono)", fontSize: 10 };
const palette = [
  "var(--color-sky-400)",
  "var(--color-teal-400)",
  "var(--color-pink-400)",
  "var(--color-emerald-400)",
  "var(--color-yellow-400)",
  "var(--color-indigo-400)",
];

function fluxColor(name: string, index: number) {
  if (name === "PDCSAP_FLUX") return "var(--color-blue-400)";
  if (name === "SAP_FLUX") return "var(--color-purple-400)";
  return palette[index % palette.length];
}

function isComparisonFlux(name: string) {
  return name === "PDCSAP_FLUX" || name === "SAP_FLUX";
}

function readCadences(time: Float64Array, flux: Float64Array, quality?: Float64Array) {
  const points: Cadence[] = [];
  for (let index = 0; index < time.length; index++) {
    if (Number.isFinite(flux[index]) && (!quality || quality[index] === 0)) {
      points.push({ time: time[index], flux: flux[index] });
    }
  }
  return points;
}

export function FluxCharts({ observation }: { observation: FitsObservation }) {
  const [unflaggedOnly, setUnflaggedOnly] = useState(false);
  const { aperture, quality, series } = observation;
  const comparison = series.filter(({ name }) => isComparisonFlux(name));
  const [enabled, setEnabled] = useState(
    () =>
      new Set((comparison.length === 2 ? comparison : series.slice(0, 1)).map(({ name }) => name)),
  );
  const [normalize, setNormalize] = useState(comparison.length === 2);
  const [seriesIndex, setSeriesIndex] = useState(0);
  const qualityFilter = unflaggedOnly ? quality?.flags : undefined;

  function toggleSeries(name: string) {
    setEnabled((previous) => {
      const next = new Set(previous);
      if (!next.delete(name)) next.add(name);
      return next;
    });
  }

  return (
    <Tabs defaultValue="light-curve" activationMode="manual" className="min-h-0 flex-1 gap-0">
      <div className="flex flex-wrap items-center justify-between gap-x-4 border-b px-3">
        <TabsList
          variant="line"
          aria-label="Chart view"
          className="gap-3 group-data-horizontal/tabs:h-9"
        >
          <TabsTrigger value="light-curve">Light curve</TabsTrigger>
          <TabsTrigger value="distribution">Flux distribution</TabsTrigger>
        </TabsList>
        {quality ? (
          <Label className="flex items-center gap-2 py-2">
            <input
              type="checkbox"
              checked={unflaggedOnly}
              onChange={(event) => setUnflaggedOnly(event.target.checked)}
              className="size-4 accent-primary"
            />
            Hide flagged cadences
          </Label>
        ) : null}
      </div>
      <TabsContent
        value="light-curve"
        className="flex min-h-0 flex-col p-3 data-[state=inactive]:hidden"
      >
        <LightCurvePanel
          observation={observation}
          qualityFilter={qualityFilter}
          enabled={enabled}
          normalize={normalize}
          onToggleSeries={toggleSeries}
          onNormalize={setNormalize}
        />
      </TabsContent>
      <TabsContent
        value="distribution"
        className="flex min-h-0 flex-col p-3 data-[state=inactive]:hidden"
      >
        <DistributionPanel
          observation={observation}
          qualityFilter={qualityFilter}
          seriesIndex={seriesIndex}
          onSelect={setSeriesIndex}
        />
      </TabsContent>
      {aperture || (unflaggedOnly && quality) ? (
        <div className="flex shrink-0 flex-wrap gap-x-4 gap-y-1 border-t px-3 py-2 text-xs text-muted-foreground">
          {aperture ? (
            <span>
              {aperture.kind === "pipeline" ? "Pipeline aperture" : "Full pixel stamp"} ·{" "}
              {aperture.pixelCount} pixels
            </span>
          ) : null}
          {unflaggedOnly && quality ? <span>{quality.name} = 0</span> : null}
        </div>
      ) : null}
    </Tabs>
  );
}

function LightCurvePanel({
  observation,
  qualityFilter,
  enabled,
  normalize,
  onToggleSeries,
  onNormalize,
}: {
  observation: FitsObservation;
  qualityFilter?: Float64Array;
  enabled: ReadonlySet<string>;
  normalize: boolean;
  onToggleSeries: (name: string) => void;
  onNormalize: (normalize: boolean) => void;
}) {
  const { series, time, timeLabel } = observation;

  const { curves, omitted, units, cadenceCount } = useMemo(() => {
    const curves = [];
    const omitted: string[] = [];
    const units = new Set<string | null>();
    for (const [index, item] of series.entries()) {
      if (!enabled.has(item.name)) continue;
      let points = readCadences(time, item.flux, qualityFilter);
      if (points.length && normalize) {
        const median = medianFlux(points);
        if (!(median > 0)) {
          omitted.push(item.name);
          continue;
        }
        points = points.map(({ time, flux }) => ({ time, flux: flux / median }));
      }
      if (points.length) units.add(item.unit);
      curves.push({
        id: item.name,
        color: fluxColor(item.name, index),
        line: isComparisonFlux(item.name),
        points,
      });
    }
    let cadenceCount = curves[0]?.points.length ?? 0;
    if (curves.length > 1) {
      const times = new Set<number>();
      for (const { points } of curves) {
        for (const point of points) times.add(point.time);
      }
      cadenceCount = times.size;
    }
    return { curves, omitted, units, cadenceCount };
  }, [enabled, normalize, qualityFilter, series, time]);

  const unit = units.values().next().value;
  const yLabel = normalize
    ? "Normalized flux"
    : units.size > 1
      ? "Flux (native units)"
      : unit
        ? `Flux (${unit})`
        : "Flux";

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
        <div role="group" aria-label="Visible flux columns" className="flex flex-wrap gap-1.5">
          {series.map(({ name, unit }, index) => (
            <Button
              key={name}
              type="button"
              size="xs"
              variant="outline"
              aria-pressed={enabled.has(name)}
              className="rounded-full aria-pressed:bg-muted [&[aria-pressed=false]]:opacity-50 [&[aria-pressed=false]]:line-through"
              title={unit ? `${name} (${unit})` : name}
              onClick={() => onToggleSeries(name)}
            >
              <span
                aria-hidden="true"
                className="size-2 rounded-full"
                style={{ backgroundColor: fluxColor(name, index) }}
              />
              {name}
            </Button>
          ))}
        </div>
        <Label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={normalize}
            onChange={(event) => onNormalize(event.target.checked)}
            className="size-4 accent-primary"
          />
          Normalize flux
        </Label>
      </div>
      {omitted.length ? (
        <p role="status" className="text-xs text-muted-foreground">
          {omitted.join(", ")} requires a positive median for normalization.
        </p>
      ) : null}
      <LightCurveChart series={curves} xLabel={timeLabel} yLabel={yLabel} />
      <p className="text-xs text-muted-foreground">
        {countFormat.format(cadenceCount)} usable cadences
      </p>
    </div>
  );
}

function medianFlux(points: Cadence[]) {
  const sorted = Float64Array.from(points, ({ flux }) => flux).sort();
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
}

function DistributionPanel({
  observation,
  qualityFilter,
  seriesIndex,
  onSelect,
}: {
  observation: FitsObservation;
  qualityFilter?: Float64Array;
  seriesIndex: number;
  onSelect: (index: number) => void;
}) {
  const { time, series } = observation;
  const { flux, unit, name } = series[seriesIndex];
  const { bins, count } = useMemo(() => {
    const points = readCadences(time, flux, qualityFilter);
    return { bins: histogram(points), count: points.length };
  }, [time, flux, qualityFilter]);
  const fluxLabel = unit ? `Flux (${unit})` : "Flux";
  const step = bins.length > 1 ? bins[1].center - bins[0].center : 0;

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      {series.length > 1 ? (
        <Label className="flex items-center gap-2">
          Flux column
          <select
            value={seriesIndex}
            onChange={(event) => onSelect(Number(event.target.value))}
            className="min-h-8 max-w-44 rounded-md border bg-card px-2 font-mono outline-ring focus-visible:outline-2"
          >
            {series.map((item, index) => (
              <option key={item.name} value={index}>
                {item.name}
              </option>
            ))}
          </select>
        </Label>
      ) : (
        <span className="block text-xs text-muted-foreground">{name}</span>
      )}
      {count ? (
        <ChartContainer
          config={distributionConfig}
          className="studio-plot aspect-auto w-full min-w-0 flex-1 [&_.recharts-cartesian-axis-tick_text]:font-mono"
        >
          <BarChart
            accessibilityLayer
            title="Flux distribution"
            data={bins}
            margin={{ top: 18, right: 20, bottom: 12, left: 8 }}
          >
            <CartesianGrid stroke="var(--studio-chart-grid)" strokeDasharray="3 3" />
            <XAxis
              dataKey="index"
              tickFormatter={(index: number) =>
                bins[index] ? formatPlotNumber(bins[index].center, step) : ""
              }
              tickLine={false}
              tick={axisTick}
              tickMargin={8}
              minTickGap={25}
              height={48}
            >
              <AxisLabel value={fluxLabel} position="insideBottom" fill="var(--muted-foreground)" />
            </XAxis>
            <YAxis allowDecimals={false} tickLine={false} tick={axisTick} tickMargin={6} width={55}>
              <AxisLabel
                value="Cadences"
                position="insideLeft"
                angle={-90}
                fill="var(--muted-foreground)"
                style={{ textAnchor: "middle" }}
              />
            </YAxis>
            <ChartTooltip
              content={
                <ChartTooltipContent
                  labelFormatter={(_, payload) => {
                    const bin = bins[payload[0]?.payload?.index];
                    return bin
                      ? `${formatPlotNumber(bin.lower, step)} to ${formatPlotNumber(bin.upper, step)}`
                      : "";
                  }}
                />
              }
            />
            <Bar
              dataKey="count"
              fill="var(--color-count)"
              fillOpacity={0.8}
              radius={[2, 2, 0, 0]}
              isAnimationActive={false}
            />
          </BarChart>
        </ChartContainer>
      ) : (
        <p
          role="status"
          className="studio-plot grid flex-1 place-items-center px-3 text-center text-xs text-muted-foreground"
        >
          No finite flux values match the quality filter.
        </p>
      )}
      <p className="text-xs text-muted-foreground">{countFormat.format(count)} usable cadences</p>
    </div>
  );
}

function histogram(points: Cadence[]) {
  if (!points.length) return [];
  let min = Infinity;
  let max = -Infinity;
  for (const { flux } of points) {
    min = Math.min(min, flux);
    max = Math.max(max, flux);
  }
  const size = min === max ? 1 : Math.min(32, Math.ceil(Math.sqrt(points.length)));
  const width = (max - min) / size;
  const bins = Array.from({ length: size }, (_, index) => ({
    index,
    lower: min + index * width,
    center: min + (index + 0.5) * width,
    upper: index === size - 1 ? max : min + (index + 1) * width,
    count: 0,
  }));
  for (const { flux } of points) {
    const index = width > 0 ? Math.min(size - 1, Math.floor((flux - min) / width)) : 0;
    bins[index].count++;
  }
  return bins;
}
