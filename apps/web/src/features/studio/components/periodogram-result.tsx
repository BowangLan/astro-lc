import { useMemo } from "react";
import { Button } from "@/components/ui/button";
import type { PeriodSearchResult } from "@/lib/periodogram/period-search/period-search-types";
import type { PeriodAnalysisSettings } from "../model/period-analysis";
import type { ChartDataColumn } from "../model/chart-data";
import { AnalysisChart } from "./analysis-chart";

export function PeriodogramResult({
  result,
  settings,
  index,
  onSelect,
  onReset,
}: {
  result: PeriodSearchResult;
  settings: PeriodAnalysisSettings;
  index: number;
  onSelect: (index: number) => void;
  onReset: () => void;
}) {
  const extraColumns = useMemo<ChartDataColumn[]>(
    () => [
      { key: "duration", label: "Transit duration (days)", valueAt: (row) => result.duration[row] },
      { key: "epoch", label: "Transit epoch (days)", valueAt: (row) => result.transitTime[row] },
    ],
    [result],
  );
  const manual = settings.selectedIndex !== null;
  const selectedMaximum = manual && index === result.bestIndex;
  const markers = useMemo(
    () => [
      {
        index: result.bestIndex,
        label: selectedMaximum ? "Selected period · maximum power" : "Maximum power",
        color: "var(--color-amber-400)",
      },
      ...(manual && index !== result.bestIndex
        ? [{ index, label: "Selected period", color: "var(--color-pink-400)" }]
        : []),
    ],
    [result.bestIndex, selectedMaximum, manual, index],
  );
  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 text-xs tabular-nums">
        <div className="flex flex-wrap gap-x-3 gap-y-1">
          <span className="inline-flex items-center gap-1">
            <span aria-hidden="true" className="size-2 rounded-full bg-amber-400" />
            Max power period: {Number(result.period[result.bestIndex].toPrecision(6))} d
            {selectedMaximum ? " · selected" : ""}
          </span>
          {manual && !selectedMaximum ? (
            <span className="inline-flex items-center gap-1">
              <span aria-hidden="true" className="size-2 rounded-full bg-pink-400" />
              Selected: {Number(result.period[index].toPrecision(6))} d
            </span>
          ) : null}
        </div>
        {manual ? (
          <Button type="button" size="xs" variant="outline" onClick={onReset}>
            Use Max Power
          </Button>
        ) : null}
      </div>
      <AnalysisChart
        title="Periodogram"
        extraColumns={extraColumns}
        x={result.period}
        y={result.power}
        xLabel="Period (days)"
        yLabel={settings.search.method === "bls" ? "BLS power" : "LS power"}
        mode={settings.periodogramMode}
        markers={markers}
        selectedIndex={index}
        selectedLabel={manual ? "Selected period" : "Maximum power"}
        onSelect={onSelect}
        onClearSelection={onReset}
        clearSelectionAnnouncement="Using the maximum-power period."
        selectionHelp="Click a trial period to update Folded Flux. Arrow keys step through tested periods; Home and End jump to the first and last trial. Escape returns to maximum power."
      />
      <details className="shrink-0 text-[0.6875rem] text-muted-foreground">
        <summary className="cursor-pointer outline-ring focus-visible:outline-2">
          Search Details
        </summary>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 pt-2 tabular-nums">
          <dt>Max Power Period (days)</dt>
          <dd className="break-words">{result.period[result.bestIndex]}</dd>
          {manual ? (
            <>
              <dt>Selected Period (days)</dt>
              <dd className="break-words">{result.period[index]}</dd>
            </>
          ) : null}
          <dt>Tested Minimum (days)</dt>
          <dd className="break-words">{result.period[0]}</dd>
          <dt>Tested Maximum (days)</dt>
          <dd className="break-words">{result.period.at(-1)}</dd>
          <dt>Trial Periods</dt>
          <dd>{result.period.length.toLocaleString()}</dd>
          <dt>Retained Samples</dt>
          <dd>{result.curve.time.length.toLocaleString()}</dd>
          <dt>Weighting</dt>
          <dd>{result.weighting === "weighted" ? "Uncertainty weighted" : "Equal weights"}</dd>
        </dl>
        <ul className="list-disc space-y-1 pt-2 pl-4">
          {result.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      </details>
    </>
  );
}
