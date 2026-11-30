import { ChartActions } from "./chart-actions";
import { useChartFilters } from "../hooks/use-chart-filters";
import { matchingChartRows } from "../model/chart-data";
import { histogramChartData } from "../model/chart-data-adapters";
import { readLayerCadences } from "../model/layer-cadences";
import type { Cadence } from "../model/layer-cadences";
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
import { fluxChartApertureLabels } from "../model/flux-chart-metadata";
import {
  layerConfigCacheKey,
  methodShortLabel,
  summarizeLayerConfig,
} from "../model/light-curve-layer";
import type { ActiveLayerConfig, LightCurveLayer } from "../model/light-curve-layer";
import type { LayerCurveState } from "../state/layer-extraction-store";
import { apertureColor, fluxColor } from "../model/layer-colors";
import { CurveLayers } from "./curve-layers";
import type { CurveLayerControl } from "./curve-layers";
import { LightCurveChart } from "./light-curve-chart";
import { pixelCoordinates } from "../model/pixel-selection";
import { emptyLayers } from "../state/studio-store";
import {
  useActiveDataset,
  useActiveLayerExtractions,
  useStudioActions,
  useStudioSelector,
} from "../hooks/use-studio-store";

const emptyHiddenLayers: ReadonlySet<string> = new Set();
const countFormat = new Intl.NumberFormat("en");
const distributionConfig = {
  count: { label: "Cadences", color: "var(--color-blue-400)" },
} satisfies ChartConfig;
const axisTick = { fill: "var(--muted-foreground)", fontFamily: "var(--font-mono)", fontSize: 10 };
function isComparisonFlux(name: string) {
  return name === "PDCSAP_FLUX" || name === "SAP_FLUX";
}

interface StatusMessage {
  id: string;
  label: string;
  methodLabel: string;
  pending: boolean;
  warning?: boolean;
  message: string;
}

function collectStatusMessages(
  series: FitsObservation["series"],
  customLayers: readonly LightCurveLayer[],
  hidden: ReadonlySet<string>,
  extractedCurves: ReadonlyMap<string, LayerCurveState>,
  aperturePreview: readonly number[] | null,
  previewConfig: ActiveLayerConfig | null,
  previewKey: string | null,
): StatusMessage[] {
  const statusMessages: StatusMessage[] = [];
  for (const item of series) {
    if (
      !hidden.has(`source:${item.name}`) &&
      item.processing &&
      (item.processing.status === "unavailable" || item.processing.message)
    )
      statusMessages.push({
        id: `source:${item.name}`,
        label: item.name,
        methodLabel: item.processing.method.toUpperCase(),
        pending: false,
        warning: item.processing.status === "ready",
        message: item.processing.message ?? "PLD correction is unavailable for this observation.",
      });
  }
  for (const layer of customLayers) {
    if (hidden.has(`aperture:${layer.id}`)) continue;
    const methodLabel = methodShortLabel(layer.config.method);
    const state = extractedCurves.get(layerConfigCacheKey(layer.config));
    if (!state || state.status !== "ready")
      statusMessages.push({
        id: `aperture:${layer.id}`,
        label: layer.name,
        methodLabel,
        pending: !state || state.status === "pending",
        message:
          state?.status === "unavailable"
            ? state.message
            : `Calculating ${methodLabel} light curve…`,
      });
    else if (state.warnings?.length)
      statusMessages.push({
        id: `aperture:${layer.id}`,
        label: layer.name,
        methodLabel,
        pending: false,
        warning: true,
        message: state.warnings.join(" "),
      });
  }
  if (aperturePreview?.length && previewConfig && previewKey) {
    const state = extractedCurves.get(previewKey);
    const methodLabel = methodShortLabel(previewConfig.method);
    if (!state || state.status !== "ready")
      statusMessages.push({
        id: "preview",
        label: `Aperture Preview (${methodLabel})`,
        methodLabel,
        pending: !state || state.status === "pending",
        message:
          state?.status === "unavailable" ? state.message : `Calculating ${methodLabel} preview…`,
      });
    else if (state.warnings?.length)
      statusMessages.push({
        id: "preview",
        label: `Aperture Preview (${methodLabel})`,
        methodLabel,
        pending: false,
        warning: true,
        message: state.warnings.join(" "),
      });
  }
  return statusMessages;
}

export function FluxCharts({ observation }: { observation: FitsObservation }) {
  const dataset = useActiveDataset();
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const aperturePreview = useStudioSelector((state) => state.aperturePreview);
  const previewConfig = useStudioSelector((state) => state.previewConfig);
  const extractedCurves = useActiveLayerExtractions();
  const {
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

  const customLayers = dataset?.layers ?? emptyLayers;
  const hidden = dataset?.hiddenLayers ?? emptyHiddenLayers;
  const outlierLayers = dataset?.outlierLayers;
  const { quality, series, pixelFrames, time, timeLabel } = observation;
  const comparison = series.filter(({ name }) => isComparisonFlux(name));
  const [unflaggedOnly, setUnflaggedOnly] = useState(false);
  const [normalize, setNormalize] = useState(comparison.length === 2);
  const [seriesIndex, setSeriesIndex] = useState(0);
  const latestLayerId = customLayers.at(-1)?.id ?? null;
  const [chartSelection, setChartSelection] = useState<{ view: string; layerId: number | null }>(
    () => ({ view: "light-curve", layerId: latestLayerId }),
  );
  const chartView = chartSelection.layerId === latestLayerId ? chartSelection.view : "light-curve";
  const qualityFilter = unflaggedOnly ? quality?.flags : undefined;
  const previewKey = useMemo(
    () => (previewConfig ? layerConfigCacheKey(previewConfig) : null),
    [previewConfig],
  );

  const statusMessages = useMemo(
    () =>
      collectStatusMessages(
        series,
        customLayers,
        hidden,
        extractedCurves,
        aperturePreview,
        previewConfig,
        previewKey,
      ),
    [series, customLayers, hidden, extractedCurves, aperturePreview, previewConfig, previewKey],
  );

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
        title: `${unit ? `${label} (${unit})` : label}${outlierLayers?.has(id) ? " · Outliers removed (5σ)" : ""}`,
        actions:
          id === "preview" ? (
            actions
          ) : (
            <div className="flex flex-col gap-2">
              <Label className="cursor-pointer gap-2 px-1 py-1 text-xs">
                <input
                  type="checkbox"
                  checked={outlierLayers?.has(id) ?? false}
                  onChange={() => toggleOutliers(id)}
                  className="size-3.5 accent-primary"
                />
                Remove Outliers
              </Label>
              <p className="px-1 text-xs text-muted-foreground">
                Iterative 5σ flux clipping, up to 5 iterations. Applies to this layer only.
              </p>
              {actions}
            </div>
          ),
      });
      if (!visible) return;
      let points = readLayerCadences(time, fluxAt, qualityFilter, outlierLayers?.has(id));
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
            onClick={() => removePixel(index)}
          >
            Remove Pixel
          </Button>,
        );
      });
    }
    customLayers.forEach((layer) => {
      const config = layer.config;
      const state = extractedCurves.get(layerConfigCacheKey(config));
      const methodLabel = methodShortLabel(config.method);
      const unit =
        config.method === "sff" && config.inputSource === "series"
          ? (series.find((s) => s.name === config.seriesName)?.unit ?? null)
          : (pixelFrames?.unit ?? series[0]?.unit ?? null);
      const resolvedPixelCount =
        state?.status === "ready" ? state.aperturePixels?.length : layer.pixels?.length;
      add(
        `aperture:${layer.id}`,
        `${layer.name} · ${methodLabel}`,
        apertureColor(layer.id),
        unit,
        (i) => (state?.status === "ready" ? state.flux[i] : NaN),
        false,
        <LayerActions
          layer={layer}
          resolvedPixelCount={resolvedPixelCount}
          onRename={renameLayer}
          onDuplicate={openDuplicateLayer}
          onRemove={removeLayer}
          onInspect={isolateLayer}
        />,
      );
    });
    if (pixelFrames && aperturePreview?.length && previewConfig && previewKey) {
      const state = extractedCurves.get(previewKey);
      const methodLabel = methodShortLabel(previewConfig.method);
      add(
        "preview",
        `Aperture Preview (${methodLabel}) · ${aperturePreview.length} Pixels`,
        "var(--color-sky-400)",
        pixelFrames.unit,
        (i) => (state?.status === "ready" ? state.flux[i] : NaN),
        false,
      );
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
    customLayers,
    extractedCurves,
    aperturePreview,
    previewConfig,
    previewKey,
    renameLayer,
    openDuplicateLayer,
    removeLayer,
    isolateLayer,
    removePixel,
    outlierLayers,
    toggleOutliers,
  ]);
  const unit = units.values().next().value;
  const yLabel = normalize
    ? "Normalized flux"
    : units.size > 1
      ? "Flux (native units)"
      : unit
        ? `Flux (${unit})`
        : "Flux";
  const apertureLabels = fluxChartApertureLabels(
    curves.filter((curve) => curve.points.length > 0),
    observation.aperture,
    customLayers.map((layer) => {
      const state = extractedCurves.get(layerConfigCacheKey(layer.config));
      return {
        id: layer.id,
        pixelCount: state?.status === "ready" ? state.aperturePixels?.length : undefined,
      };
    }),
  );
  return (
    <Tabs
      value={aperturePreview !== null ? "light-curve" : chartView}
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
              {statusMessages.map(({ id, label, methodLabel, pending, warning, message }) => (
                <p key={id} className="flex items-start gap-1.5">
                  {pending ? (
                    <Spinner aria-hidden="true" className="mt-0.5 size-3 shrink-0" />
                  ) : null}
                  <span>
                    {label}:{" "}
                    {pending || warning ? message : `${methodLabel} unavailable. ${message}`}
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
        <DistributionPanel
          observation={observation}
          qualityFilter={qualityFilter}
          removeOutliers={outlierLayers?.has(`source:${series[seriesIndex].name}`) ?? false}
          seriesIndex={seriesIndex}
          onSelect={setSeriesIndex}
        />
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
  series: {
    id: string;
    label: string;
    color: string;
    line: boolean;
    breakAtMissing: boolean;
    points: Cadence[];
  }[];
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
  resolvedPixelCount,
  onRename,
  onDuplicate,
  onRemove,
  onInspect,
}: {
  layer: LightCurveLayer;
  resolvedPixelCount?: number;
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
      <span className="px-1 py-1 text-muted-foreground">
        {summarizeLayerConfig(layer.config, resolvedPixelCount, layer.apertureLabel)}
      </span>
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

function medianFlux(points: Cadence[]) {
  const sorted = Float64Array.from(points, ({ flux }) => flux).sort();
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
}

function DistributionPanel({
  observation,
  qualityFilter,
  removeOutliers,
  seriesIndex,
  onSelect,
}: {
  observation: FitsObservation;
  qualityFilter?: Float64Array;
  removeOutliers: boolean;
  seriesIndex: number;
  onSelect: (index: number) => void;
}) {
  const { time, series } = observation;
  const { flux, unit, name, processing } = series[seriesIndex];
  const { bins, count } = useMemo(() => {
    const points = readLayerCadences(
      time,
      (cadence) => flux[cadence],
      qualityFilter,
      removeOutliers,
    );
    return { bins: histogram(points), count: points.length };
  }, [time, flux, qualityFilter, removeOutliers]);
  const fluxLabel = unit ? `Flux (${unit})` : "Flux";
  const { filters, setFilters } = useChartFilters(`${name}:${fluxLabel}`);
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
          {count
            ? "No bins match these filters. Clear a filter to see the distribution."
            : "No finite flux values match the quality filter."}
        </p>
      )}
      <CadenceSummary
        observation={observation}
        count={count}
        filtered={Boolean(qualityFilter)}
        apertureLabels={fluxChartApertureLabels(
          [{ id: `source:${name}`, label: name }],
          observation.aperture,
          [],
        )}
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
