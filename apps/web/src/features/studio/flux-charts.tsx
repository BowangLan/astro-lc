import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Scatter, ScatterChart, XAxis, YAxis, ZAxis } from "recharts";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { FitsObservation } from "./fits";

interface Cadence {
  time: number;
  flux: number;
}

const seriesColor = "var(--studio-plot)";
const countFormat = new Intl.NumberFormat("en");
const axisFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 6 });
const scatterConfig = {
  time: { label: "Time" },
  flux: { label: "Flux", color: seriesColor },
} satisfies ChartConfig;
const distributionConfig = {
  count: { label: "Cadences", color: seriesColor },
} satisfies ChartConfig;

function formatAxis(value: number) {
  return Math.abs(value) >= 1e7 || (value !== 0 && Math.abs(value) < 0.001)
    ? value.toExponential(3)
    : axisFormat.format(value);
}

export function FluxCharts({ observation }: { observation: FitsObservation }) {
  const [seriesIndex, setSeriesIndex] = useState(0);
  const [unflaggedOnly, setUnflaggedOnly] = useState(false);
  const { time, series, quality, aperture, timeLabel } = observation;
  const { name, unit, flux } = series[seriesIndex];
  const cadences = useMemo(() => {
    const points: Cadence[] = [];
    for (let index = 0; index < time.length; index++) {
      if (Number.isFinite(flux[index]) && (!unflaggedOnly || quality?.flags[index] === 0)) {
        points.push({ time: time[index], flux: flux[index] });
      }
    }
    return points;
  }, [time, flux, unflaggedOnly, quality]);

  const fluxLabel = unit ? `Flux (${unit})` : "Flux";
  const emptyPlot = (
    <p
      role="status"
      className="grid min-h-72 place-items-center p-6 text-center text-sm text-muted-foreground"
    >
      No finite flux values match the quality filter.
    </p>
  );

  return (
    <Tabs defaultValue="light-curve" activationMode="manual" className="gap-0">
      <div className="border-b px-4 sm:px-5">
        <TabsList
          variant="line"
          aria-label="Chart view"
          className="gap-3 group-data-horizontal/tabs:h-11"
        >
          <TabsTrigger value="light-curve">Light curve</TabsTrigger>
          <TabsTrigger value="distribution">Flux distribution</TabsTrigger>
        </TabsList>
      </div>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3 px-4 pt-4 text-xs sm:px-5">
        {series.length > 1 ? (
          <Label className="flex items-center gap-2">
            Flux column
            <select
              value={seriesIndex}
              onChange={(event) => setSeriesIndex(Number(event.target.value))}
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
          <span className="font-mono text-muted-foreground">{name}</span>
        )}
        {quality ? (
          <Label className="flex items-center gap-2">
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
      <TabsContent value="light-curve">
        {cadences.length ? (
          <LightCurve cadences={cadences} timeLabel={timeLabel} fluxLabel={fluxLabel} />
        ) : (
          emptyPlot
        )}
      </TabsContent>
      <TabsContent value="distribution">
        {cadences.length ? (
          <FluxDistribution cadences={cadences} fluxLabel={fluxLabel} />
        ) : (
          emptyPlot
        )}
      </TabsContent>
      <div
        role="status"
        className="flex flex-wrap gap-x-4 gap-y-1 border-t px-4 py-3 text-xs text-muted-foreground sm:px-5"
      >
        <span>{countFormat.format(cadences.length)} usable cadences</span>
        {aperture ? (
          <span>
            {aperture.kind === "pipeline" ? "Pipeline aperture" : "Full pixel stamp"} ·{" "}
            {aperture.pixelCount} pixels
          </span>
        ) : null}
        {unflaggedOnly && quality ? <span>{quality.name} = 0</span> : null}
      </div>
    </Tabs>
  );
}

const plotClass = "aspect-auto h-[clamp(16rem,38vw,29rem)] w-full min-w-0";
const plotMargin = { top: 8, right: 16, bottom: 4, left: 0 };
const displayLimit = 2400;

function LightCurve({
  cadences,
  timeLabel,
  fluxLabel,
}: {
  cadences: Cadence[];
  timeLabel: string;
  fluxLabel: string;
}) {
  const points = useMemo(() => sampleExtrema(cadences), [cadences]);

  return (
    <figure className="px-3 pt-4 pb-3 sm:px-5">
      <ChartContainer config={scatterConfig} className={plotClass}>
        <ScatterChart accessibilityLayer title="Flux over time" margin={plotMargin}>
          <CartesianGrid vertical={false} strokeDasharray="3 4" />
          <XAxis
            type="number"
            dataKey="time"
            name={timeLabel}
            domain={["auto", "auto"]}
            tickFormatter={formatAxis}
            tickLine={false}
            tickMargin={8}
            minTickGap={24}
          />
          <YAxis
            type="number"
            dataKey="flux"
            name={fluxLabel}
            domain={["auto", "auto"]}
            tickFormatter={formatAxis}
            tickLine={false}
            tickMargin={6}
            width="auto"
          />
          <ZAxis range={[16, 16]} />
          <ChartTooltip
            cursor={{ strokeDasharray: "3 3" }}
            content={
              <ChartTooltipContent
                hideLabel
                formatter={(value, name) => (
                  <div className="flex w-full items-center justify-between gap-3">
                    <span className="text-muted-foreground">{name}</span>
                    <span className="font-mono tabular-nums">
                      {typeof value === "number" ? formatAxis(value) : value}
                    </span>
                  </div>
                )}
              />
            }
          />
          <Scatter
            name={fluxLabel}
            data={points}
            fill="var(--color-flux)"
            fillOpacity={0.65}
            shape="circle"
            isAnimationActive={false}
          />
        </ScatterChart>
      </ChartContainer>
      <figcaption className="flex flex-wrap justify-between gap-1 px-1 text-xs text-muted-foreground">
        <span>
          {timeLabel} · {fluxLabel}
        </span>
        {points.length < cadences.length ? (
          <span>{countFormat.format(points.length)} points plotted</span>
        ) : null}
      </figcaption>
    </figure>
  );
}

function sampleExtrema(points: Cadence[]) {
  if (points.length <= displayLimit) return points;
  const sampled = [points[0]];
  const bucketCount = (displayLimit - 2) / 2;
  const interiorLength = points.length - 2;
  for (let bucket = 0; bucket < bucketCount; bucket++) {
    const start = 1 + Math.floor((bucket * interiorLength) / bucketCount);
    const end = 1 + Math.floor(((bucket + 1) * interiorLength) / bucketCount);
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

function FluxDistribution({ cadences, fluxLabel }: { cadences: Cadence[]; fluxLabel: string }) {
  const bins = useMemo(() => histogram(cadences), [cadences]);
  return (
    <figure className="px-3 pt-4 pb-3 sm:px-5">
      <ChartContainer config={distributionConfig} className={plotClass}>
        <BarChart accessibilityLayer title="Flux distribution" data={bins} margin={plotMargin}>
          <CartesianGrid vertical={false} strokeDasharray="3 4" />
          <XAxis
            dataKey="index"
            tickFormatter={(index: number) => (bins[index] ? formatAxis(bins[index].center) : "")}
            tickLine={false}
            tickMargin={8}
            minTickGap={28}
          />
          <YAxis allowDecimals={false} tickLine={false} tickMargin={6} width="auto" />
          <ChartTooltip
            content={
              <ChartTooltipContent
                labelFormatter={(_, payload) => {
                  const bin = bins[payload[0]?.payload?.index];
                  return bin ? `${formatAxis(bin.lower)} to ${formatAxis(bin.upper)}` : "";
                }}
              />
            }
          />
          <Bar
            dataKey="count"
            fill="var(--color-count)"
            radius={[3, 3, 0, 0]}
            isAnimationActive={false}
          />
        </BarChart>
      </ChartContainer>
      <figcaption className="px-1 text-xs text-muted-foreground">
        {fluxLabel} · Cadences per bin
      </figcaption>
    </figure>
  );
}

function histogram(points: Cadence[]) {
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
