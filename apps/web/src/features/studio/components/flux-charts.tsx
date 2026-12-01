import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import { matchingChartRows } from "../model/chart-data";
import { histogramChartData } from "../model/chart-data-adapters";
import {
  layerChartSeries,
  layerHistogram,
  layerApertureLabel,
  layerDistributionStatus,
} from "../model/layer-chart-data";
import type { LayerChartSeries } from "../model/layer-chart-data";
import type { LayerSnapshot } from "../model/layer-snapshot";
import { Plus } from "lucide-react";
import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Label as AxisLabel, XAxis, YAxis } from "recharts";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { FitsObservation } from "../model/fits";
import { formatPlotNumber } from "../model/chart-format";
import { summarizeLayerConfig } from "../model/light-curve-layer";
import type { LightCurveLayer } from "../model/light-curve-layer";
import { CurveLayers } from "./curve-layers";
import type { CurveLayerControl } from "./curve-layers";
import { LightCurveChart } from "./light-curve-chart";
import { defaultPeriodAnalysis } from "../model/period-analysis";
import { useStudioDebugDisplay } from "../hooks/use-studio-debug-record";

import {
  useLayerSnapshot,
  useActiveDataset,
  useStudioActions,
  useStudioSelector,
} from "../hooks/use-studio-store";

const countFormat = new Intl.NumberFormat("en");
const distributionConfig = {
  count: { label: "Cadences", color: "var(--color-blue-400)" },
} satisfies ChartConfig;
const axisTick = { fill: "var(--muted-foreground)", fontFamily: "var(--font-mono)", fontSize: 10 };
export function FluxCharts({ observation }: { observation: FitsObservation }) {
  const dataset = useActiveDataset();
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const { layers: snapshots, activeLayer, preview } = useLayerSnapshot();
  const builderOpen = useStudioSelector((state) => state.apertureBuilder !== null);
  const {
    configureAnalysis,
    activateLayer,
    clearPixelSelection,
    openCreateLayer,
    openDuplicateLayer,
    renameLayer,
    removeLayer,
    toggleLayer,
    toggleOutliers,
    isolateLayer,
    removePixel,
  } = useStudioActions();

  const { quality, series, pixelFrames, time, timeLabel } = observation;
  const unflaggedOnly = (dataset?.analysis ?? defaultPeriodAnalysis).hideFlagged;
  const [normalize, setNormalize] = useState(
    () =>
      series.some((item) => item.name === "PDCSAP_FLUX") &&
      series.some((item) => item.name === "SAP_FLUX"),
  );
  const latestLayerId = dataset?.layers?.at(-1)?.id ?? null;
  const [chartSelection, setChartSelection] = useState<{ view: string; layerId: number | null }>(
    () => ({ view: "light-curve", layerId: latestLayerId }),
  );
  const chartView = chartSelection.layerId === latestLayerId ? chartSelection.view : "light-curve";
  const qualityFilter = unflaggedOnly ? quality?.flags : undefined;
  const chartLayers = useMemo(
    () => (preview ? [...snapshots, preview] : snapshots),
    [snapshots, preview],
  );
  const statusMessages = chartLayers
    .filter((layer) => layer.visible)
    .flatMap((layer) => {
      if (layer.data.status === "pending")
        return [
          { id: layer.id, label: layer.label, pending: true, message: "Calculating light curve…" },
        ];
      if (layer.data.status === "unavailable")
        return [{ id: layer.id, label: layer.label, pending: false, message: layer.data.message }];
      return layer.warnings.length
        ? [{ id: layer.id, label: layer.label, pending: false, message: layer.warnings.join(" ") }]
        : [];
    });
  const layers: CurveLayerControl[] = chartLayers.map((layer) => ({
    id: layer.id,
    label: layer.label,
    color: layer.color,
    visible: layer.visible,
    active: activeLayer?.id === layer.id,
    title: `${layer.label}${layer.unit ? ` (${layer.unit})` : ""}${layer.removeOutliers ? " · Outliers removed (5σ)" : ""}`,
    actions:
      layer.origin === "preview" ? undefined : (
        <div className="flex flex-col gap-2">
          <Button
            type="button"
            size="xs"
            variant="outline"
            onClick={() => activateLayer(layer.id)}
            disabled={activeLayer?.id === layer.id}
          >
            {activeLayer?.id === layer.id ? "Active Layer" : "Use as Active Layer"}
          </Button>
          <Label className="cursor-pointer gap-2 px-1 py-1 text-xs">
            <input
              type="checkbox"
              checked={layer.removeOutliers}
              onChange={() => toggleOutliers(layer.id)}
              className="size-3.5 accent-primary"
            />
            Remove Outliers
          </Label>
          <p className="px-1 text-xs text-muted-foreground">
            Iterative 5σ flux clipping, up to 5 iterations. Applies to this layer only.
          </p>
          {layer.config ? (
            <p className="px-1 text-xs text-muted-foreground">
              {summarizeLayerConfig(
                layer.config,
                layer.aperture?.pixelCount ?? undefined,
                layer.aperture?.label ?? undefined,
              )}
            </p>
          ) : null}
          {layer.origin === "custom" && layer.config && layer.customLayerId !== null ? (
            <LayerActions
              layer={{
                id: layer.customLayerId,
                name: layer.name,
                config: layer.config,
                apertureLabel: layer.aperture?.label ?? undefined,
              }}
              onRename={renameLayer}
              onDuplicate={openDuplicateLayer}
              onRemove={removeLayer}
              onInspect={isolateLayer}
            />
          ) : null}
          {layer.pixelIndex !== null ? (
            <Button
              variant="ghost"
              size="sm"
              className="w-full justify-start"
              onClick={() => removePixel(layer.pixelIndex!)}
            >
              Remove Pixel
            </Button>
          ) : null}
        </div>
      ),
  }));
  const { curves, omitted, units, cadenceCount, apertureLabels } = useMemo(() => {
    const curves: LayerChartSeries[] = [];
    const omitted: string[] = [];
    const units = new Set<string | null>();
    const indices = new Set<number>();
    const apertureLabels: string[] = [];
    for (const layer of chartLayers) {
      if (!layer.visible) continue;
      const curve = layerChartSeries(layer, normalize);
      if (!curve) {
        if (layer.data.status === "ready" && layer.data.processed.points.length)
          omitted.push(layer.label);
        continue;
      }
      curves.push(curve);
      if (curve.points.length) {
        units.add(layer.unit);
        const label = layerApertureLabel(layer);
        if (label) apertureLabels.push(label);
      }
      for (const point of curve.points) indices.add(point.index);
    }
    return { curves, omitted, units, cadenceCount: indices.size, apertureLabels };
  }, [chartLayers, normalize]);
  useStudioDebugDisplay({ normalizeFlux: normalize, curves });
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
      value={builderOpen ? "light-curve" : chartView}
      onValueChange={(view) => setChartSelection({ view, layerId: latestLayerId })}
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
          <TabsTrigger value="distribution" disabled={builderOpen} className="text-xs @lg:text-sm">
            Flux Distribution
          </TabsTrigger>
        </TabsList>
        {quality ? (
          <Label className="gap-1.5 py-1.5 text-xs @lg:gap-2 @lg:py-2 @lg:text-sm">
            <input
              type="checkbox"
              aria-label="Hide Flagged Cadences"
              checked={unflaggedOnly}
              onChange={(event) => configureAnalysis({ hideFlagged: event.target.checked })}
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
            <CurveLayers
              layers={layers}
              onToggle={toggleLayer}
              trailingAction={
                <Button type="button" variant="outline" size="xs" onClick={openCreateLayer}>
                  <Plus aria-hidden="true" />
                  New Layer
                </Button>
              }
            />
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
              <Button type="button" size="xs" variant="ghost" onClick={clearPixelSelection}>
                Clear Selected Pixels
              </Button>
            ) : null}
          </div>
          {statusMessages.length ? (
            <div
              role="status"
              className="max-h-24 shrink-0 space-y-1 overflow-y-auto text-xs text-muted-foreground"
            >
              {statusMessages.map(({ id, label, pending, message }) => (
                <p key={id} className="flex items-start gap-1.5">
                  {pending ? (
                    <Spinner aria-hidden="true" className="mt-0.5 size-3 shrink-0" />
                  ) : null}
                  <span>
                    {label}: {message}
                  </span>
                </p>
              ))}
            </div>
          ) : null}
          {omitted.length ? (
            <p role="status" className="text-xs text-muted-foreground">
              {omitted.join(", ")} requires a positive median for normalization.
            </p>
          ) : null}
          <StudioLightCurveChart
            series={curves}
            xLabel={timeLabel}
            yLabel={yLabel}
            times={time}
            idleLabel={pixelFrames ? "Median frame" : "No time selected"}
          />
          <CadenceSummary
            observation={observation}
            count={cadenceCount}
            filtered={Boolean(qualityFilter)}
            apertureLabels={apertureLabels}
          />
        </div>
      </TabsContent>
      <TabsContent
        value="distribution"
        className="flex min-h-0 flex-col p-2 @lg:p-3 data-[state=inactive]:hidden"
      >
        <DistributionPanel observation={observation} layer={activeLayer} filtered={unflaggedOnly} />
      </TabsContent>
    </Tabs>
  );
}

function StudioLightCurveChart({
  series,
  xLabel,
  yLabel,
  times,
  idleLabel,
}: {
  series: LayerChartSeries[];
  xLabel: string;
  yLabel: string;
  times: Float64Array;
  idleLabel: string;
}) {
  const cadenceIndex = useStudioSelector((state) => state.cadenceIndex);
  const { selectCadence } = useStudioActions();
  const timeline = useMemo(
    () => ({
      times,
      index: cadenceIndex,
      onSelect: selectCadence,
      idleLabel,
    }),
    [times, cadenceIndex, selectCadence, idleLabel],
  );
  return <LightCurveChart series={series} xLabel={xLabel} yLabel={yLabel} timeline={timeline} />;
}

function LayerActions({
  layer,
  onRename,
  onDuplicate,
  onRemove,
  onInspect,
}: {
  layer: LightCurveLayer;
  onRename: (id: number, name: string) => void;
  onDuplicate: (layer: LightCurveLayer) => void;
  onRemove: (id: number) => void;
  onInspect: (id: number) => void;
}) {
  return (
    <div className="flex flex-col gap-1 text-xs">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          const value = new FormData(event.currentTarget).get("name");
          if (typeof value === "string") onRename(layer.id, value);
        }}
      >
        <label className="block px-1 py-1" htmlFor={`layer-name-${layer.id}`}>
          Name
        </label>
        <div className="flex gap-1">
          <input
            id={`layer-name-${layer.id}`}
            name="name"
            defaultValue={layer.name}
            maxLength={80}
            required
            className="h-7 min-w-0 flex-1 rounded border bg-background px-2"
          />
          <Button type="submit" size="xs" variant="outline">
            Save
          </Button>
        </div>
      </form>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="justify-start"
        onClick={() => onDuplicate(layer)}
      >
        Duplicate &amp; Configure…
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="justify-start"
        onClick={() => onInspect(layer.id)}
      >
        Show Only This Layer
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="justify-start text-destructive"
        onClick={() => onRemove(layer.id)}
      >
        Remove Layer
      </Button>
    </div>
  );
}

function DistributionPanel({
  observation,
  layer,
  filtered,
}: {
  observation: FitsObservation;
  layer: LayerSnapshot | null;
  filtered: boolean;
}) {
  const { bins, count } = useMemo(() => layerHistogram(layer), [layer]);
  const unit = layer?.unit;
  const fluxLabel = unit ? `Flux (${unit})` : "Flux";
  const { filters, setFilters } = useChartFilters(`${layer?.id}:${unit}`);
  const data = useMemo(() => histogramChartData(bins, fluxLabel), [bins, fluxLabel]);
  const matchingRows = useMemo(() => matchingChartRows(data, filters), [data, filters]);
  const visibleBins = useMemo(
    () => (matchingRows ? matchingRows.map((row) => bins[row]) : bins),
    [bins, matchingRows],
  );
  const step = bins.length > 1 ? bins[1].center - bins[0].center : 0;

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      <ChartActions
        title="Flux Distribution"
        data={data}
        filters={filters}
        onFiltersChange={setFilters}
        matchingRows={matchingRows}
      />
      <p className="text-[0.6875rem] text-muted-foreground">
        X filters bin centers; Y filters cadence counts. Raw Data lists all histogram bins.
      </p>
      <span className="block text-xs text-muted-foreground">
        {layer?.label ?? "No active layer"}
      </span>
      {visibleBins.length ? (
        <ChartContainer
          config={distributionConfig}
          className="min-h-0 aspect-auto w-full min-w-0 flex-1 [&_.recharts-cartesian-axis-tick_text]:font-mono"
        >
          <BarChart
            accessibilityLayer
            title="Flux Distribution"
            data={visibleBins}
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
          {layerDistributionStatus(layer) ??
            "No bins match these filters. Clear a filter to see the distribution."}
        </p>
      )}
      <CadenceSummary
        observation={observation}
        count={count}
        filtered={filtered}
        apertureLabels={layer && layerApertureLabel(layer) ? [layerApertureLabel(layer)!] : []}
      />
    </div>
  );
}

function CadenceSummary({
  observation: { quality },
  count,
  filtered,
  apertureLabels,
}: {
  observation: FitsObservation;
  count: number;
  filtered: boolean;
  apertureLabels: readonly string[];
}) {
  return (
    <div className="flex shrink-0 flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
      <span>{countFormat.format(count)} usable cadences</span>
      {apertureLabels.map((label, index) => (
        <span key={`${index}:${label}`}>{label}</span>
      ))}
      {filtered && quality ? <span>{quality.name} = 0</span> : null}
    </div>
  );
}
