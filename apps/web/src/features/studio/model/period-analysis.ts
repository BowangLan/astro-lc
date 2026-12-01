import type { FluxInput } from "../../../lib/lightcurve/light-curve-data";
import type { PeriodSearchOptions } from "@/lib/periodogram/period-search/period-search-types";
import type { FitsObservation } from "./fits";
import type { NativeLayerCurve } from "./layer-snapshot";
import { foldSecondsPerDay } from "@/lib/lightcurve/fold/fold-time-arithmetic";

export type AnalysisChartMode = "scatter" | "line";
export interface PeriodAnalysisSettings {
  search: PeriodSearchOptions;
  hideFlagged: boolean;
  qualityBitmask?: number;
  selectedIndex: number | null;
  customPeriod: number | null;
  customEpoch?: number | null;
  binMinutes?: number | null;
  periodogramMode: AnalysisChartMode;
  foldedFluxMode: AnalysisChartMode;
}

export const defaultPeriodAnalysis: PeriodAnalysisSettings = {
  search: {
    method: "bls",
    flatten: true,
    windowLength: 101,
    frequencyFactor: 10,
    durations: [0.05, 0.1, 0.15, 0.2, 0.25, 0.33],
  },
  hideFlagged: false,
  selectedIndex: null,
  customPeriod: null,
  periodogramMode: "line",
  foldedFluxMode: "scatter",
};

function timeFactorInDays(observation: FitsObservation): number {
  // Older in-memory observations predate timeUnit; standard mission time labels are in days.
  const unit = (
    observation.timeUnit ??
    (/\b(?:days?|BJD|BTJD|BKJD|MJD|JD)\b/i.test(observation.timeLabel) ? "d" : "")
  )
    .trim()
    .toLowerCase();
  const factor =
    ["d", "day", "days"].includes(unit) || /^(?:bjd|jd)\s*-/.test(unit)
      ? 1
      : ["s", "sec", "second", "seconds"].includes(unit)
        ? 1 / 86400
        : ["h", "hr", "hour", "hours"].includes(unit)
          ? 1 / 24
          : ["min", "minute", "minutes"].includes(unit)
            ? 1 / 1440
            : ["ms"].includes(unit)
              ? 1 / 86400000
              : NaN;
  if (!Number.isFinite(factor))
    throw new Error(
      `Period analysis needs a recognized time unit; this observation uses ${observation.timeUnit ?? "an unspecified unit"}.`,
    );
  return factor;
}

/** Analysis adapts native time only; cadence selection and clipping already happened. */
export function analysisFluxInput(
  curve: NativeLayerCurve,
  observation: FitsObservation,
): FluxInput {
  const factor = timeFactorInDays(observation);
  return {
    ...curve,
    time: factor === 1 ? curve.time : Float64Array.from(curve.time, (time) => time * factor),
    timeMetadata: {
      ...curve.timeMetadata,
      unit: "d",
      referenceBjd: observation.metadata?.bjdRef ?? null,
    },
  };
}

export function effectivePeriodIndex(selected: number | null, best: number, count: number) {
  return selected !== null && Number.isInteger(selected) && selected >= 0 && selected < count
    ? selected
    : best;
}

export function parseCustomPeriod(text: string): number | string {
  const period = Number(text);
  if (!(period > 0) || !Number.isFinite(period))
    return "Enter a finite period greater than zero, in days.";
  if (!Number.isFinite(period * foldSecondsPerDay))
    return "This period is too large to fold. Enter a smaller number of days.";
  return period;
}
