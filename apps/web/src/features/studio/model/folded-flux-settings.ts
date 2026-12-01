import type { PeriodAnalysisSettings } from "./period-analysis";

/** The published tutorial uses one Sector 1 SPOC PDC curve, not a stitched collection. */
export function piMensaeTutorialSettings(settings: PeriodAnalysisSettings): PeriodAnalysisSettings {
  return {
    ...settings,
    hideFlagged: true,
    qualityBitmask: 17087,
    search: {
      ...settings.search,
      flatten: true,
      windowLength: 1001,
      excludeTimeRanges: [[1346, 1350]],
      outlierSigma: 6,
    },
    customPeriod: 6.27,
    customEpoch: 1325.504,
    binMinutes: 5,
    foldedFluxMode: "scatter",
  };
}

export interface FoldedFluxDraft {
  epoch: string;
  binMinutes: string;
  windowLength: string;
  outlierSigma: string;
  excludeTimeRanges: string;
  qualityBitmask: string;
}

export function foldedFluxDraft(settings: PeriodAnalysisSettings): FoldedFluxDraft {
  return {
    epoch: settings.customEpoch?.toString() ?? "",
    binMinutes: settings.binMinutes?.toString() ?? "",
    windowLength: settings.search.flatten ? settings.search.windowLength.toString() : "",
    outlierSigma: settings.search.outlierSigma?.toString() ?? "",
    excludeTimeRanges:
      settings.search.excludeTimeRanges?.map((range) => range.join(", ")).join("; ") ?? "",
    qualityBitmask: settings.qualityBitmask?.toString() ?? "4294967295",
  };
}

export function parseFoldedFluxSettings(
  draft: FoldedFluxDraft,
  settings: PeriodAnalysisSettings,
): PeriodAnalysisSettings {
  const optional = (text: string) => (text.trim() ? Number(text) : undefined);
  const customEpoch = optional(draft.epoch);
  const binMinutes = optional(draft.binMinutes);
  const windowLength = optional(draft.windowLength);
  const outlierSigma = optional(draft.outlierSigma);
  const qualityBitmask = Number(draft.qualityBitmask);
  if (customEpoch !== undefined && !Number.isFinite(customEpoch))
    throw new Error("Epoch must be finite, or blank for the periodogram epoch.");
  if (binMinutes !== undefined && (!(binMinutes > 0) || !Number.isFinite(binMinutes)))
    throw new Error("Bin size must be positive, or blank for unbinned samples.");
  if (
    windowLength !== undefined &&
    (!Number.isInteger(windowLength) ||
      windowLength < 3 ||
      windowLength > 1001 ||
      windowLength % 2 !== 1)
  )
    throw new Error(
      "Flatten window must be an odd integer from 3 to 1001, or blank to disable flattening.",
    );
  if (outlierSigma !== undefined && (!(outlierSigma > 0) || !Number.isFinite(outlierSigma)))
    throw new Error("Clipping sigma must be positive, or blank to disable clipping.");
  if (!Number.isInteger(qualityBitmask) || qualityBitmask < 0 || qualityBitmask > 0xffffffff)
    throw new Error("Quality bitmask must be an integer from 0 to 4294967295.");
  const excludeTimeRanges = draft.excludeTimeRanges.trim()
    ? draft.excludeTimeRanges.split(";").map((text) => {
        const parts = text.split(",");
        const start = Number(parts[0]),
          end = Number(parts[1]);
        if (
          parts.length !== 2 ||
          parts.some((part) => !part.trim()) ||
          !Number.isFinite(start + end) ||
          end < start
        )
          throw new Error("Use start, end pairs separated by semicolons for excluded times.");
        return [start, end] as const;
      })
    : [];
  const unchangedSearch =
    (windowLength !== undefined) === settings.search.flatten &&
    (windowLength ?? settings.search.windowLength) === settings.search.windowLength &&
    outlierSigma === settings.search.outlierSigma &&
    excludeTimeRanges.length === (settings.search.excludeTimeRanges?.length ?? 0) &&
    excludeTimeRanges.every(
      ([start, end], i) =>
        start === settings.search.excludeTimeRanges![i][0] &&
        end === settings.search.excludeTimeRanges![i][1],
    );
  return {
    ...settings,
    customEpoch: customEpoch ?? null,
    binMinutes: binMinutes ?? null,
    qualityBitmask:
      qualityBitmask === (settings.qualityBitmask ?? 0xffffffff)
        ? settings.qualityBitmask
        : qualityBitmask,
    search: unchangedSearch
      ? settings.search
      : {
          ...settings.search,
          flatten: windowLength !== undefined,
          windowLength: windowLength ?? settings.search.windowLength,
          outlierSigma,
          excludeTimeRanges,
        },
  };
}
