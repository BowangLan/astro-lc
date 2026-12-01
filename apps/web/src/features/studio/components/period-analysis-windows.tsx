import { useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import type { BinnedLightCurve } from "@/lib/lightcurve/bin/bin-lightcurve";
import type { FoldedFlux } from "../../../lib/lightcurve/light-curve-data";
import { usePeriodAnalysis } from "../hooks/use-period-analysis";
import { useFoldedFlux } from "../hooks/use-folded-flux";
import { useStudioActions, useStudioSelector } from "../hooks/use-studio-store";
import { effectivePeriodIndex } from "../model/period-analysis";
import type { AnalysisChartMode, PeriodAnalysisSettings } from "../model/period-analysis";
import type { LayerSnapshot } from "../model/layer-snapshot";
import type { ChartDataColumn } from "../model/chart-data";
import { AnalysisChart } from "./analysis-chart";
import { StudioWindow } from "./studio-window";
import { PeriodogramResult } from "./periodogram-result";
import { PeriodogramSettingsDialog } from "./periodogram-settings-dialog";
import { ActiveLayerTitle } from "./active-layer-title";
import { FoldedPeriodControl } from "./folded-period-control";
import { FoldedFluxSettingsDialog } from "./folded-flux-settings-dialog";

export function PeriodAnalysisWindows() {
  const {
    dataset,
    settings,
    activeLayer,
    visibleLayerCount,
    source,
    snapshot,
    error: inputError,
    pendingMessage,
    configureAnalysis,
  } = usePeriodAnalysis();
  const { configureFoldedAnalysis } = useStudioActions();
  const layerTitle = (
    <ActiveLayerTitle
      layer={activeLayer}
      visibleLayerCount={visibleLayerCount}
      hasDataset={Boolean(dataset)}
    />
  );
  const result = snapshot.status === "ready" ? snapshot.result : null;
  const index = result
    ? effectivePeriodIndex(settings.selectedIndex, result.bestIndex, result.period.length)
    : null;
  const foldRequest = useMemo(
    () =>
      result && index !== null
        ? {
            input: result.curve,
            period: settings.customPeriod ?? result.period[index],
            epoch: settings.customEpoch ?? result.transitTime[index],
            binMinutes: settings.binMinutes ?? null,
          }
        : null,
    [result, index, settings.customPeriod, settings.customEpoch, settings.binMinutes],
  );
  const folding = useFoldedFlux(foldRequest);
  const folded = folding.result?.folded ?? null;
  const pending = snapshot.status === "pending" || source?.data.status === "pending";
  const error = inputError ?? (snapshot.status === "error" ? snapshot.message : null);
  const recovery =
    source?.data.status === "unavailable"
      ? "Show another flux layer in Light Curve."
      : "Adjust Periodogram Settings or show another flux layer in Light Curve.";
  const empty = dataset?.observation
    ? "Show a flux layer in Light Curve to calculate its periodogram and folded flux."
    : "Load an observation to analyze a flux layer.";
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3 md:flex-row">
      <div className="flex min-h-64 min-w-0 flex-1 flex-col [&>section]:flex-1">
        <StudioWindow
          label="Periodogram"
          titleAccessory={layerTitle}
          actions={
            <PeriodogramSettingsDialog
              options={settings.search}
              hideFlagged={settings.hideFlagged}
              periodogramMode={settings.periodogramMode}
              onApply={(search, hideFlagged, periodogramMode) =>
                configureAnalysis({ search, hideFlagged, periodogramMode })
              }
            />
          }
        >
          <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto p-2">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.6875rem] text-muted-foreground">
              <span>
                {settings.search.method === "bls" ? "BLS" : "Lomb–Scargle"} ·{" "}
                {settings.search.flatten ? "Flattened flux" : "Source flux"}
              </span>
              <span>
                {settings.hideFlagged
                  ? `Quality rejection mask ${settings.qualityBitmask ?? 4294967295}`
                  : "All quality flags"}
              </span>
              {result && !error ? (
                <span>
                  {result.weighting === "weighted" ? "Uncertainty weighted" : "Equal weights"}
                </span>
              ) : null}
              {source?.removeOutliers ? <span>Outlier clipping on</span> : null}
            </div>
            {result && index !== null && !error ? (
              <PeriodogramResult
                key={`${dataset?.id}:${source?.id}`}
                result={result}
                settings={settings}
                index={index}
                onSelect={(selectedIndex) => configureAnalysis({ selectedIndex })}
                onReset={() => configureAnalysis({ selectedIndex: null })}
              />
            ) : (
              <AnalysisStatus
                pending={pending}
                pendingMessage={pendingMessage}
                error={error}
                recovery={recovery}
                empty={empty}
              />
            )}
          </div>
        </StudioWindow>
      </div>
      <div className="flex min-h-64 min-w-0 flex-1 flex-col [&>section]:flex-1">
        <StudioWindow
          label="Folded Flux"
          titleAccessory={layerTitle}
          actions={
            <div
              role="group"
              aria-label="Folded Flux chart type"
              className="inline-flex shrink-0 items-center gap-0.5 rounded-lg bg-muted p-0.5"
            >
              <FoldedFluxSettingsDialog settings={settings} onApply={configureFoldedAnalysis} />
              {(["line", "scatter"] as const).map((mode) => (
                <Button
                  key={mode}
                  type="button"
                  size="xs"
                  variant={settings.foldedFluxMode === mode ? "outline" : "ghost"}
                  aria-pressed={settings.foldedFluxMode === mode}
                  disabled={!dataset}
                  title={
                    mode === "line"
                      ? "Connect measurements in phase order"
                      : "Show individual measurements"
                  }
                  onClick={() => configureAnalysis({ foldedFluxMode: mode })}
                >
                  {mode === "line" ? "Line" : "Scatter"}
                </Button>
              ))}
            </div>
          }
        >
          <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto p-2">
            {folded && result && !error && !folding.error ? (
              <FoldedFluxResult
                key={`${dataset?.id}:${source?.id}`}
                folded={folded}
                binned={folding.result?.binned ?? null}
                settings={settings}
                source={source}
                timeReference={dataset?.observation?.timeLabel}
                hasTransit={
                  settings.search.method === "bls" && index !== null && result.duration[index] > 0
                }
                onReset={() => configureAnalysis({ selectedIndex: null })}
                onPeriodChange={(customPeriod) => configureAnalysis({ customPeriod })}
              />
            ) : (
              <AnalysisStatus
                pending={pending || folding.pending}
                pendingMessage={pendingMessage}
                error={error ?? folding.error}
                recovery={recovery}
                empty={empty}
              />
            )}
          </div>
        </StudioWindow>
      </div>
    </div>
  );
}

function FoldedFluxResult({
  folded,
  binned,
  settings,
  source,
  timeReference,
  hasTransit,
  onReset,
  onPeriodChange,
}: {
  folded: FoldedFlux;
  binned: BinnedLightCurve | null;
  settings: PeriodAnalysisSettings;
  source: LayerSnapshot | null;
  timeReference: string | undefined;
  hasTransit: boolean;
  onReset: () => void;
  onPeriodChange: (period: number | null) => void;
}) {
  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 text-xs">
        <FoldedPeriodControl
          key={`${folded.period}:${settings.customPeriod}`}
          period={folded.period}
          custom={settings.customPeriod !== null}
          sourceLabel={settings.selectedIndex === null ? "maximum power" : "selected period"}
          onApply={onPeriodChange}
        />
        {settings.selectedIndex !== null ? (
          <Button type="button" size="xs" variant="outline" onClick={onReset}>
            Use Max Power
          </Button>
        ) : null}
      </div>
      <p className="shrink-0 text-[0.6875rem] text-muted-foreground">
        {settings.search.flatten ? "Flattened flux" : "Source flux"}
        {settings.search.outlierSigma
          ? ` · ${settings.search.outlierSigma}σ clipping after flattening`
          : ""}
        {binned ? ` · ${settings.binMinutes} min means with RMS uncertainties` : " · Unbinned"}
      </p>
      {binned ? (
        <BinnedFoldedFluxChart
          curve={binned}
          mode={settings.foldedFluxMode}
          yLabel={
            settings.search.flatten
              ? "Relative flux"
              : source?.unit
                ? `Flux (${source.unit})`
                : "Flux"
          }
        />
      ) : (
        <FoldedFluxChart
          folded={folded}
          mode={settings.foldedFluxMode}
          yLabel={
            settings.search.flatten
              ? "Relative flux"
              : source?.unit
                ? `Flux (${source.unit})`
                : "Flux"
          }
        />
      )}
      <details className="shrink-0 text-[0.6875rem] text-muted-foreground">
        <summary className="cursor-pointer outline-ring focus-visible:outline-2">
          0 ={" "}
          {settings.customEpoch != null
            ? "custom epoch"
            : hasTransit
              ? "BLS candidate center"
              : "first retained observation"}{" "}
          · Details
        </summary>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 pt-2 tabular-nums">
          <dt>Period (days)</dt>
          <dd className="break-words">{folded.period}</dd>
          <dt>Epoch (days)</dt>
          <dd className="break-words">{folded.epoch}</dd>
          <dt>Retained samples</dt>
          <dd>{folded.time.length.toLocaleString()}</dd>
          {binned ? (
            <>
              <dt>Phase bins</dt>
              <dd>{binned.time.length.toLocaleString()}</dd>
            </>
          ) : null}
          <dt>Source time axis</dt>
          <dd className="break-words">{timeReference}</dd>
        </dl>
        <p className="pt-1">
          Epoch and inspection times use the observation’s time reference, converted to days.
        </p>
      </details>
    </>
  );
}

function BinnedFoldedFluxChart({
  curve,
  mode,
  yLabel,
}: {
  curve: BinnedLightCurve;
  mode: AnalysisChartMode;
  yLabel: string;
}) {
  const extraColumns = useMemo<ChartDataColumn[]>(
    () => [
      { key: "error", label: "RMS flux uncertainty", valueAt: (row) => curve.fluxError[row] },
      { key: "count", label: "Cadences in bin", valueAt: (row) => curve.counts[row] },
      {
        key: "start",
        label: "Bin start (days)",
        valueAt: (row) => curve.binStart + row * curve.binSize,
      },
      {
        key: "end",
        label: "Bin end (days)",
        valueAt: (row) => curve.binStart + (row + 1) * curve.binSize,
      },
    ],
    [curve],
  );
  return (
    <AnalysisChart
      title="Binned Folded Flux"
      x={curve.time}
      y={curve.flux}
      yError={curve.fluxError}
      xLabel="Phase Offset (days)"
      yLabel={yLabel}
      extraColumns={extraColumns}
      mode={mode}
      describePoint={(index) =>
        `Cadences in bin: ${curve.counts[index]} · RMS uncertainty: ${curve.fluxError[index]}`
      }
      selectionHelp="Hover to inspect each bin’s mean flux, RMS uncertainty, and cadence count."
    />
  );
}

function FoldedFluxChart({
  folded,
  yLabel,
  mode,
}: {
  folded: FoldedFlux;
  yLabel: string;
  mode: AnalysisChartMode;
}) {
  const cadenceIndex = useStudioSelector((state) => state.cadenceIndex);
  const { selectCadence } = useStudioActions();
  const extraColumns = useMemo<ChartDataColumn[]>(
    () => [
      { key: "time", label: "Observation time (days)", valueAt: (row) => folded.originalTime[row] },
      {
        key: "cadence",
        label: "Cadence index (0-based)",
        valueAt: (row) => folded.sourceIndices[row],
      },
      ...(folded.fluxError
        ? [
            {
              key: "error",
              label: "Flux uncertainty",
              valueAt: (row: number) => folded.fluxError![row],
            },
          ]
        : []),
    ],
    [folded],
  );
  const selectedIndex = cadenceIndex === null ? -1 : folded.sourceIndices.indexOf(cadenceIndex);
  const markers = useMemo(
    () =>
      selectedIndex >= 0
        ? [
            {
              index: selectedIndex,
              label: "Selected cadence",
              color: "var(--color-pink-400)",
              showLine: false,
            },
          ]
        : [],
    [selectedIndex],
  );
  return (
    <AnalysisChart
      title="Folded Flux"
      extraColumns={extraColumns}
      pickMode="point"
      x={folded.time}
      y={folded.flux}
      xLabel="Phase Offset (days)"
      yLabel={yLabel}
      mode={mode}
      markers={markers}
      selectedIndex={selectedIndex < 0 ? null : selectedIndex}
      onSelect={(index) => selectCadence(folded.sourceIndices[index])}
      onClearSelection={() => selectCadence(null)}
      describePoint={(index) =>
        `Observation time (days): ${folded.originalTime[index]} · Cadence index: ${folded.sourceIndices[index]}`
      }
      selectionHelp="Click a point to inspect its cadence. Arrow keys step in phase order; Home and End jump to the first and last phase. Escape clears selection."
    />
  );
}

function AnalysisStatus({
  pending,
  pendingMessage,
  error,
  recovery,
  empty,
}: {
  pending: boolean;
  pendingMessage: string | null;
  error: string | null;
  recovery: string;
  empty: string;
}) {
  return (
    <div
      role={error ? "alert" : "status"}
      className="flex min-h-32 flex-1 items-center justify-center gap-2 px-3 text-center text-xs text-muted-foreground"
    >
      {pending && !error ? <Spinner aria-hidden="true" /> : null}
      <div>
        <p>{error ?? (pending ? (pendingMessage ?? "Calculating period search…") : empty)}</p>
        {error ? <p className="pt-1">{recovery}</p> : null}
      </div>
    </div>
  );
}
