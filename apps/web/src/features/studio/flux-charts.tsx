import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Label as AxisLabel, XAxis, YAxis } from "recharts";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { FitsObservation } from "./fits";
import type { ApertureLayer } from "./aperture-layer";
import { formatPlotNumber } from "./chart-format";
import { apertureKey } from "./pld-worker-protocol";
import { usePldApertures } from "./use-pld-apertures";
import { apertureColor, fluxColor } from "./layer-colors";
import { CurveLayers } from "./curve-layers";
import type { CurveLayerControl } from "./curve-layers";
import { LightCurveChart } from "./light-curve-chart";
import type { Cadence } from "./light-curve-chart";
import { pixelCoordinates } from "./pixel-selection";
import type { PixelSelection } from "./pixel-selection";

const countFormat = new Intl.NumberFormat("en");
const distributionConfig = {
  count: { label: "Cadences", color: "var(--color-blue-400)" },
} satisfies ChartConfig;
const axisTick = { fill: "var(--muted-foreground)", fontFamily: "var(--font-mono)", fontSize: 10 };
function isComparisonFlux(name: string) {
  return name === "PDCSAP_FLUX" || name === "SAP_FLUX";
}
function readCadences(
  time: Float64Array,
  fluxAt: (index: number) => number,
  quality?: Float64Array,
) {
  const points: Cadence[] = [];
  for (let index = 0; index < time.length; index++) {
    if (quality && quality[index] !== 0) continue;
    const flux = fluxAt(index);
    if (Number.isFinite(flux)) points.push({ index, time: time[index], flux });
  }
  return points;
}

export function FluxCharts({
  observation,
  cadenceIndex,
  onSelectCadence,
  selectedPixels,
  onClearPixels,
  apertures,
  aperturePreview,
  onRenameAperture,
  onRemoveAperture,
  hidden,
  onToggleLayer,
  onIsolateAperture,
  onRemovePixel,
}: {
  observation: FitsObservation;
  cadenceIndex: number | null;
  onSelectCadence: (index: number | null) => void;
  selectedPixels: PixelSelection;
  onClearPixels: () => void;
  apertures: readonly ApertureLayer[];
  aperturePreview: readonly number[] | null;
  onRenameAperture: (id: number, name: string) => void;
  onRemoveAperture: (id: number) => void;
  hidden: ReadonlySet<string>;
  onToggleLayer: (id: string) => void;
  onIsolateAperture: (id: number) => void;
  onRemovePixel: (index: number) => void;
}) {
  const { quality, series, pixelFrames, time, timeLabel } = observation;
  const comparison = series.filter(({ name }) => isComparisonFlux(name));
  const [unflaggedOnly, setUnflaggedOnly] = useState(false);
  const [normalize, setNormalize] = useState(comparison.length === 2);
  const [seriesIndex, setSeriesIndex] = useState(0);
  const latestApertureId = apertures.at(-1)?.id ?? null;
  const [chartSelection, setChartSelection] = useState<{ view: string; apertureId: number | null }>(
    () => ({ view: "light-curve", apertureId: latestApertureId }),
  );
  const chartView =
    chartSelection.apertureId === latestApertureId ? chartSelection.view : "light-curve";
  const qualityFilter = unflaggedOnly ? quality?.flags : undefined;
  const pldCurves = usePldApertures(observation, apertures, aperturePreview);
  const pldMessages: {
    id: string;
    label: string;
    pending: boolean;
    warning?: boolean;
    message: string;
  }[] = [];
  for (const item of series) {
    if (
      !hidden.has(`source:${item.name}`) &&
      item.processing &&
      (item.processing.status === "unavailable" || item.processing.message)
    )
      pldMessages.push({
        id: `source:${item.name}`,
        label: item.name,
        pending: false,
        warning: item.processing.status === "ready",
        message: item.processing.message ?? "PLD correction is unavailable for this observation.",
      });
  }
  for (const aperture of apertures) {
    if (hidden.has(`aperture:${aperture.id}`)) continue;
    const state = pldCurves.get(apertureKey(aperture.pixels));
    if (!state || state.status !== "ready")
      pldMessages.push({
        id: `aperture:${aperture.id}`,
        label: aperture.name,
        pending: !state || state.status === "pending",
        message: state?.status === "unavailable" ? state.message : "Calculating PLD correction…",
      });
    else if (state.warnings?.length)
      pldMessages.push({
        id: `aperture:${aperture.id}`,
        label: aperture.name,
        pending: false,
        warning: true,
        message: state.warnings.join(" "),
      });
  }
  if (aperturePreview?.length) {
    const state = pldCurves.get(apertureKey(aperturePreview));
    if (!state || state.status !== "ready")
      pldMessages.push({
        id: "preview",
        label: "PLD Preview",
        pending: !state || state.status === "pending",
        message: state?.status === "unavailable" ? state.message : "Calculating PLD correction…",
      });
    else if (state.warnings?.length)
      pldMessages.push({
        id: "preview",
        label: "PLD Preview",
        pending: false,
        warning: true,
        message: state.warnings.join(" "),
      });
  }

  const { layers, curves, omitted, units, cadenceCount } = useMemo(() => {
    const layers: CurveLayerControl[] = [];
    const curves: {
      id: string;
      label: string;
      color: string;
      line: boolean;
      breakAtMissing: boolean;
      points: Cadence[];
    }[] = [];
    const omitted: string[] = [];
    const units = new Set<string | null>();
    function add(
      id: string,
      label: string,
      color: string,
      unit: string | null,
      fluxAt: (index: number) => number,
      line: boolean,
      actions?: React.ReactNode,
    ) {
      const visible = !hidden.has(id);
      layers.push({
        id,
        label,
        color,
        visible,
        title: unit ? `${label} (${unit})` : label,
        actions,
      });
      if (!visible) return;
      let points = readCadences(time, fluxAt, qualityFilter);
      if (normalize && points.length) {
        const median = medianFlux(points);
        if (!(median > 0)) {
          omitted.push(label);
          return;
        }
        points = points.map((point) => ({ ...point, flux: point.flux / median }));
      }
      if (points.length) units.add(unit);
      curves.push({ id, label, color, line, breakAtMissing: true, points });
    }
    series.forEach((item, index) =>
      add(
        `source:${item.name}`,
        item.name,
        fluxColor(item.name, index),
        item.unit,
        (i) => item.flux[i],
        isComparisonFlux(item.name),
      ),
    );
    if (pixelFrames) {
      const frameSize = pixelFrames.width * pixelFrames.height;
      selectedPixels.forEach((color, index) => {
        const { column, row } = pixelCoordinates(index, pixelFrames.width);
        const label = `Pixel (${column + 1}, ${row + 1})`;
        add(
          `pixel:${index}`,
          label,
          color,
          pixelFrames.unit,
          (i) => pixelFrames.values[pixelFrames.cadenceRows[i] * frameSize + index],
          true,
          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-start"
            onClick={() => onRemovePixel(index)}
          >
            Remove Pixel
          </Button>,
        );
      });
      apertures.forEach((aperture) => {
        const state = pldCurves.get(apertureKey(aperture.pixels));
        add(
          `aperture:${aperture.id}`,
          `${aperture.name} · PLD`,
          apertureColor(aperture.id),
          pixelFrames.unit,
          (i) => (state?.status === "ready" ? state.flux[i] : NaN),
          false,
          <ApertureActions
            aperture={aperture}
            onRename={onRenameAperture}
            onRemove={onRemoveAperture}
            onInspect={onIsolateAperture}
          />,
        );
      });
      if (aperturePreview !== null) {
        const state = pldCurves.get(apertureKey(aperturePreview));
        add(
          "preview",
          `PLD Preview · ${aperturePreview.length} Pixels`,
          "var(--color-sky-400)",
          pixelFrames.unit,
          (i) => (state?.status === "ready" ? state.flux[i] : NaN),
          false,
        );
      }
    }
    const indices = new Set<number>();
    for (const curve of curves) for (const point of curve.points) indices.add(point.index);
    return { layers, curves, omitted, units, cadenceCount: indices.size };
  }, [
    series,
    pixelFrames,
    time,
    qualityFilter,
    normalize,
    hidden,
    selectedPixels,
    apertures,
    pldCurves,
    aperturePreview,
    onRenameAperture,
    onRemoveAperture,
    onIsolateAperture,
    onRemovePixel,
  ]);
  const unit = units.values().next().value;
  const yLabel = normalize
    ? "Normalized flux"
    : units.size > 1
      ? "Flux (native units)"
      : unit
        ? `Flux (${unit})`
        : "Flux";
  return (
    <Tabs
      value={aperturePreview !== null ? "light-curve" : chartView}
      onValueChange={(view) => setChartSelection({ view, apertureId: latestApertureId })}
      activationMode="manual"
      className="@container min-h-0 flex-1 gap-0"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-2 border-b px-3 @lg:gap-x-4">
        <TabsList
          variant="line"
          aria-label="Chart view"
          className="gap-1 group-data-horizontal/tabs:h-9 @lg:gap-3"
        >
          <TabsTrigger value="light-curve" className="text-xs @lg:text-sm">
            Light Curve
          </TabsTrigger>
          <TabsTrigger
            value="distribution"
            disabled={aperturePreview !== null}
            className="text-xs @lg:text-sm"
          >
            Flux Distribution
          </TabsTrigger>
        </TabsList>
        {quality ? (
          <Label className="gap-1.5 py-1.5 text-xs @lg:gap-2 @lg:py-2 @lg:text-sm">
            <input
              type="checkbox"
              aria-label="Hide Flagged Cadences"
              checked={unflaggedOnly}
              onChange={(event) => setUnflaggedOnly(event.target.checked)}
              className="size-3.5 accent-primary @lg:size-4"
            />
            <span>
              Hide Flagged<span className="hidden @lg:inline"> Cadences</span>
            </span>
          </Label>
        ) : null}
      </div>
      <TabsContent
        value="light-curve"
        className="flex min-h-0 flex-col p-2 @lg:p-3 data-[state=inactive]:hidden"
      >
        <div className="flex min-h-0 flex-1 flex-col gap-2">
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
            <CurveLayers layers={layers} onToggle={onToggleLayer} />
            <Label className="gap-1.5 text-xs @lg:gap-2 @lg:text-sm">
              <input
                type="checkbox"
                checked={normalize}
                onChange={(event) => setNormalize(event.target.checked)}
                className="size-3.5 accent-primary @lg:size-4"
              />
              Normalize Flux
            </Label>
            {selectedPixels.size ? (
              <Button type="button" size="xs" variant="ghost" onClick={onClearPixels}>
                Clear Selected Pixels
              </Button>
            ) : null}
          </div>
          {pldMessages.length ? (
            <div
              role="status"
              className="max-h-24 shrink-0 space-y-1 overflow-y-auto text-xs text-muted-foreground"
            >
              {pldMessages.map(({ id, label, pending, warning, message }) => (
                <p key={id}>
                  {label}: {pending || warning ? message : `PLD unavailable. ${message}`}
                </p>
              ))}
            </div>
          ) : null}
          {omitted.length ? (
            <p role="status" className="text-xs text-muted-foreground">
              {omitted.join(", ")} requires a positive median for normalization.
            </p>
          ) : null}
          <LightCurveChart
            series={curves}
            xLabel={timeLabel}
            yLabel={yLabel}
            timeline={{
              times: time,
              index: cadenceIndex,
              onSelect: onSelectCadence,
              idleLabel: pixelFrames ? "Median frame" : "No time selected",
            }}
          />
          <CadenceSummary
            observation={observation}
            count={cadenceCount}
            filtered={Boolean(qualityFilter)}
          />
        </div>
      </TabsContent>
      <TabsContent
        value="distribution"
        className="flex min-h-0 flex-col p-2 @lg:p-3 data-[state=inactive]:hidden"
      >
        <DistributionPanel
          observation={observation}
          qualityFilter={qualityFilter}
          seriesIndex={seriesIndex}
          onSelect={setSeriesIndex}
        />
      </TabsContent>
    </Tabs>
  );
}

function ApertureActions({
  aperture,
  onRename,
  onRemove,
  onInspect,
}: {
  aperture: ApertureLayer;
  onRename: (id: number, name: string) => void;
  onRemove: (id: number) => void;
  onInspect: (id: number) => void;
}) {
  return (
    <div className="flex flex-col gap-1 text-xs">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          const value = new FormData(event.currentTarget).get("name");
          if (typeof value === "string") onRename(aperture.id, value);
        }}
      >
        <label className="block px-1 py-1" htmlFor={`aperture-name-${aperture.id}`}>
          Name
        </label>
        <div className="flex gap-1">
          <input
            id={`aperture-name-${aperture.id}`}
            name="name"
            defaultValue={aperture.name}
            maxLength={80}
            required
            className="h-7 min-w-0 flex-1 rounded border bg-background px-2"
          />
          <Button type="submit" size="xs" variant="outline">
            Save
          </Button>
        </div>
      </form>
      <span className="px-1 py-1 text-muted-foreground">
        PLD Corrected · {aperture.pixels.length} Pixels
      </span>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="justify-start"
        onClick={() => onInspect(aperture.id)}
      >
        Show Only This Aperture
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="justify-start text-destructive"
        onClick={() => onRemove(aperture.id)}
      >
        Remove Aperture
      </Button>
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
  const { flux, unit, name, processing } = series[seriesIndex];
  const { bins, count } = useMemo(() => {
    const points = readCadences(time, (cadence) => flux[cadence], qualityFilter);
    return { bins: histogram(points), count: points.length };
  }, [time, flux, qualityFilter]);
  const fluxLabel = unit ? `Flux (${unit})` : "Flux";
  const step = bins.length > 1 ? bins[1].center - bins[0].center : 0;

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      {series.length > 1 ? (
        <Label className="flex items-center gap-2">
          Flux Column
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
      {processing && (processing.status === "unavailable" || processing.message) ? (
        <p role="status" className="text-xs text-muted-foreground">
          {processing.status === "unavailable" ? "PLD unavailable. " : ""}
          {processing.message}
        </p>
      ) : null}
      {count ? (
        <ChartContainer
          config={distributionConfig}
          className="min-h-0 aspect-auto w-full min-w-0 flex-1 [&_.recharts-cartesian-axis-tick_text]:font-mono"
        >
          <BarChart
            accessibilityLayer
            title="Flux Distribution"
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
          className="min-h-0 grid flex-1 place-items-center px-3 text-center text-xs text-muted-foreground"
        >
          No finite flux values match the quality filter.
        </p>
      )}
      <CadenceSummary observation={observation} count={count} filtered={Boolean(qualityFilter)} />
    </div>
  );
}

function CadenceSummary({
  observation: { aperture, quality },
  count,
  filtered,
  showAperture = true,
}: {
  observation: FitsObservation;
  count: number;
  filtered: boolean;
  showAperture?: boolean;
}) {
  return (
    <div className="flex shrink-0 flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
      <span>{countFormat.format(count)} usable cadences</span>
      {showAperture && aperture ? (
        <span>
          {aperture.kind === "pipeline"
            ? "Pipeline Aperture"
            : aperture.kind === "threshold"
              ? "Threshold Aperture"
              : "Full Pixel Stamp"}{" "}
          · {aperture.pixelCount} pixels
        </span>
      ) : null}
      {filtered && quality ? <span>{quality.name} = 0</span> : null}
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
