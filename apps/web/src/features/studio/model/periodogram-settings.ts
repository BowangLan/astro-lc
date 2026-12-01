import type { PeriodSearchOptions } from "@/lib/periodogram/period-search/period-search-types";
import type { AnalysisChartMode } from "./period-analysis";

export interface PeriodogramSettingsDraft {
  method: PeriodSearchOptions["method"];
  flatten: boolean;
  hideFlagged: boolean;
  minimumPeriod: string;
  maximumPeriod: string;
  windowLength: string;
  frequencyFactor: string;
  durations: string;
  periodogramMode: AnalysisChartMode;
}

export type PeriodogramSettingsField =
  | "minimumPeriod"
  | "maximumPeriod"
  | "windowLength"
  | "frequencyFactor"
  | "durations";
export type PeriodogramSettingsErrors = Partial<Record<PeriodogramSettingsField, string>>;

export function periodogramSettingsDraft(
  options: PeriodSearchOptions,
  hideFlagged: boolean,
  periodogramMode: AnalysisChartMode,
): PeriodogramSettingsDraft {
  return {
    method: options.method,
    flatten: options.flatten,
    hideFlagged,
    minimumPeriod: options.minimumPeriod?.toString() ?? "",
    maximumPeriod: options.maximumPeriod?.toString() ?? "",
    windowLength: options.windowLength.toString(),
    frequencyFactor: options.frequencyFactor.toString(),
    durations: options.durations.join(", "),
    periodogramMode,
  };
}

/** Inactive drafts never replace the last applied BLS/flatten configuration. */
export function parsePeriodogramSettings(
  draft: PeriodogramSettingsDraft,
  previous: PeriodSearchOptions,
):
  | { valid: false; errors: PeriodogramSettingsErrors }
  | {
      valid: true;
      search: PeriodSearchOptions;
      hideFlagged: boolean;
      periodogramMode: AnalysisChartMode;
    } {
  const errors: PeriodogramSettingsErrors = {};
  const minimumPeriod = draft.minimumPeriod.trim() ? Number(draft.minimumPeriod) : undefined;
  const maximumPeriod = draft.maximumPeriod.trim() ? Number(draft.maximumPeriod) : undefined;
  if (minimumPeriod !== undefined && (!(minimumPeriod > 0) || !Number.isFinite(minimumPeriod)))
    errors.minimumPeriod =
      "Minimum period must be a finite positive number of days, or blank for automatic.";
  if (maximumPeriod !== undefined && (!(maximumPeriod > 0) || !Number.isFinite(maximumPeriod)))
    errors.maximumPeriod =
      "Maximum period must be a finite positive number of days, or blank for automatic.";
  if (
    !errors.minimumPeriod &&
    !errors.maximumPeriod &&
    minimumPeriod !== undefined &&
    maximumPeriod !== undefined &&
    maximumPeriod <= minimumPeriod
  )
    errors.maximumPeriod = "Maximum period must exceed minimum period.";

  const frequencyFactor = Number(draft.frequencyFactor);
  if (!(frequencyFactor > 0) || !Number.isFinite(frequencyFactor))
    errors.frequencyFactor =
      "Frequency factor must be a finite positive number. Smaller values test more periods.";

  const windowLength = draft.flatten ? Number(draft.windowLength) : previous.windowLength;
  if (
    draft.flatten &&
    (!Number.isInteger(windowLength) ||
      windowLength < 3 ||
      windowLength > 1001 ||
      windowLength % 2 !== 1)
  )
    errors.windowLength = "Flatten window must be an odd integer from 3 to 1001 cadences.";

  const durations =
    draft.method === "bls"
      ? draft.durations.split(",").map((value) => Number(value.trim()))
      : previous.durations;
  if (draft.method === "bls") {
    if (!durations.length || durations.some((value) => !(value > 0) || !Number.isFinite(value)))
      errors.durations = "Enter comma-separated finite positive transit durations in days.";
    else if (
      !errors.minimumPeriod &&
      minimumPeriod !== undefined &&
      Math.min(...durations) >= minimumPeriod
    )
      errors.durations = "At least one transit duration must be shorter than minimum period.";
  }
  if (Object.keys(errors).length) return { valid: false, errors };

  const search: PeriodSearchOptions = {
    ...previous,
    method: draft.method,
    flatten: draft.flatten,
    minimumPeriod,
    maximumPeriod,
    frequencyFactor,
    windowLength,
    durations,
  };
  const unchanged =
    search.method === previous.method &&
    search.flatten === previous.flatten &&
    search.minimumPeriod === previous.minimumPeriod &&
    search.maximumPeriod === previous.maximumPeriod &&
    search.frequencyFactor === previous.frequencyFactor &&
    search.windowLength === previous.windowLength &&
    durations.length === previous.durations.length &&
    durations.every((value, index) => value === previous.durations[index]);
  return {
    valid: true,
    // Display-only edits must not invalidate the worker or reset a manual candidate.
    search: unchanged ? previous : search,
    hideFlagged: draft.hideFlagged,
    periodogramMode: draft.periodogramMode,
  };
}
