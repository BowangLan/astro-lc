import type { PeriodAnalysisSnapshot } from "../state/period-analysis-store";
import type { StudioDebugStore } from "../state/studio-debug-store";
import type { StudioStore } from "../state/studio-store";
import { selectActiveDataset } from "../state/studio-store";

export type DebugStageName =
  | "display"
  | "raw"
  | "layer"
  | "input"
  | "flattened"
  | "masked"
  | "clipped"
  | "folded"
  | "binned";
type NumericArray = Float32Array | Float64Array | Uint32Array;
export interface DebugStage {
  sourcePath: string;
  columns: Record<string, NumericArray>;
}
export interface DebugFileIdentity {
  name: string;
  size: number;
  sha256: string;
}
export interface DebugReference {
  source: { filename: string; sha256: string; url: string; tutorial: string };
  versions: Record<string, string>;
  expected: {
    inputCount: number;
    retainedCount: number;
    time: number[];
    flux: number[];
    fluxError: number[];
  };
}
export interface DebugReading {
  store: StudioStore;
  analysis: PeriodAnalysisSnapshot;
  observed: ReturnType<StudioDebugStore["getSnapshot"]>;
  file: DebugFileIdentity | null;
  reference: DebugReference | null;
  loadError: string | null;
}

/** JSON has no IEEE nonfinite literals. Preserve missingness explicitly, never turn it into zero. */
export function debugJson(value: unknown): unknown {
  if (typeof value === "number" && !Number.isFinite(value)) return String(value);
  if (value === null || typeof value !== "object") return value;
  if (ArrayBuffer.isView(value))
    return Array.from(value as unknown as ArrayLike<number>, (v) => debugJson(v));
  if (value instanceof Set) return [...value].map(debugJson);
  if (value instanceof Map) return [...value].map(([key, entry]) => [key, debugJson(entry)]);
  if (Array.isArray(value)) return value.map(debugJson);
  return Object.fromEntries(Object.entries(value).map(([key, entry]) => [key, debugJson(entry)]));
}

export function numericSummary(values: ArrayLike<number>) {
  const finite = Array.from(values)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  const middle = Math.floor(finite.length / 2);
  const median = !finite.length
    ? null
    : finite.length % 2
      ? finite[middle]
      : finite[middle - 1] / 2 + finite[middle] / 2;
  return {
    count: values.length,
    finite: finite.length,
    nonfinite: values.length - finite.length,
    min: finite[0] ?? null,
    max: finite.at(-1) ?? null,
    median,
  };
}

function columns(curve: {
  time: Float64Array;
  flux: Float32Array | Float64Array;
  fluxError?: Float32Array | Float64Array;
  sourceIndices?: Uint32Array;
}) {
  return {
    time: curve.time,
    flux: curve.flux,
    ...(curve.fluxError ? { fluxError: curve.fluxError } : {}),
    ...(curve.sourceIndices ? { sourceIndices: curve.sourceIndices } : {}),
  };
}

export function debugStages(reading: DebugReading): Partial<Record<DebugStageName, DebugStage>> {
  const dataset = selectActiveDataset(reading.store.getSnapshot());
  const layer = reading.store.getLayerSnapshot(dataset?.id ?? null).activeLayer;
  const stages: Partial<Record<DebugStageName, DebugStage>> = {};
  if (dataset?.observation && layer?.data.status === "ready") {
    stages.raw = {
      sourcePath: "activeLayer.data.raw + dataset.observation.time",
      columns: {
        ...columns({ ...layer.data.raw, time: dataset.observation.time }),
        ...(dataset.observation.quality ? { quality: dataset.observation.quality.flags } : {}),
      },
    };
    stages.layer = {
      sourcePath: "activeLayer.data.processed.curve",
      columns: columns(layer.data.processed.curve),
    };
    const input = reading.store.getAnalysisInput(dataset.id).curve;
    if (input)
      stages.input = {
        sourcePath: "StudioStore.getAnalysisInput(dataset.id).curve",
        columns: columns(input),
      };
  }
  const display = reading.observed.display?.curves.find(
    (curve) => curve.id === dataset?.activeLayerId,
  );
  if (display)
    stages.display = {
      sourcePath:
        "FluxCharts.curves[].points (after display normalization, before chart filters/zoom)",
      columns: {
        time: Float64Array.from(display.points, (point) => point.time),
        flux: Float64Array.from(display.points, (point) => point.flux),
        sourceIndices: Uint32Array.from(display.points, (point) => point.index),
      },
    };
  if (reading.analysis.status === "ready") {
    for (const name of ["flattened", "masked", "clipped"] as const) {
      const curve = reading.analysis.trace?.[name];
      if (curve)
        stages[name] = {
          sourcePath: `PeriodAnalysisSnapshot.trace.${name}`,
          columns: columns(curve),
        };
    }
    const fold = reading.observed.fold;
    // Reject old worker/chart observations while a new analysis result is being painted.
    if (fold?.request?.input === reading.analysis.result.curve && fold.result) {
      stages.folded = {
        sourcePath: "FoldedFluxResponse.result.folded",
        columns: { ...columns(fold.result.folded), originalTime: fold.result.folded.originalTime },
      };
      const binned = fold.result.binned;
      if (binned)
        stages.binned = {
          sourcePath: "FoldedFluxResponse.result.binned",
          columns: { ...columns(binned), counts: binned.counts },
        };
    }
  }
  return stages;
}

export function debugStatus(reading: DebugReading) {
  const dataset = selectActiveDataset(reading.store.getSnapshot());
  if (reading.loadError) return { state: "error", message: reading.loadError };
  if (!dataset) return { state: "empty", message: "Load a fixture or open a FITS file." };
  if (reading.analysis.status === "error")
    return { state: "error", message: reading.analysis.message };
  const fold = reading.observed.fold;
  if (reading.analysis.status !== "ready" || fold?.request?.input !== reading.analysis.result.curve)
    return { state: "pending", message: "Waiting for analysis and folding workers." };
  if (fold.error) return { state: "error", message: fold.error };
  if (!fold.result || fold.pending)
    return { state: "pending", message: "Waiting for folding worker." };
  const title = fold.result.binned ? "Binned Folded Flux" : "Folded Flux";
  const chart = reading.observed.charts.get(title);
  if (
    chart?.sourceX !== (fold.result.binned ?? fold.result.folded).time ||
    chart.width <= 0 ||
    chart.height <= 0
  )
    return {
      state: "pending",
      message: "Waiting for the chart to draw the current worker output.",
    };
  return { state: "ready", message: "Current worker output reached the chart." };
}

export function compareDebugColumn(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number,
) {
  let maxAbsoluteError = 0,
    worstIndex: number | null = null,
    mismatches = Math.abs(actual.length - expected.length);
  for (let i = 0; i < Math.min(actual.length, expected.length); i++) {
    const a = actual[i],
      b = expected[i];
    const error =
      Object.is(a, b) || (Number.isNaN(a) && Number.isNaN(b))
        ? 0
        : Number.isFinite(a) && Number.isFinite(b)
          ? Math.abs(a - b)
          : Infinity;
    if (error > maxAbsoluteError) {
      maxAbsoluteError = error;
      worstIndex = i;
    }
    if (error > tolerance) mismatches++;
  }
  return {
    actualCount: actual.length,
    expectedCount: expected.length,
    tolerance,
    maxAbsoluteError: Number.isFinite(maxAbsoluteError) ? maxAbsoluteError : "Infinity",
    worstIndex,
    mismatches,
    pass: mismatches === 0,
  };
}

export function compareDebugReference(reading: DebugReading) {
  const reference = reading.reference;
  if (!reference) return { status: "unavailable", reason: "No native reference is loaded." };
  if (!reading.file) return { status: "unavailable", reason: "Waiting for original FITS SHA256." };
  if (reading.file.sha256 !== reference.source.sha256)
    return {
      status: "unavailable",
      reason: "dataset.file SHA256 differs from reference.source.sha256.",
      actualSha256: reading.file.sha256,
      expectedSha256: reference.source.sha256,
    };
  const stage = debugStages(reading).binned;
  if (debugStatus(reading).state !== "ready" || !stage)
    return {
      status: "unavailable",
      reason: "Wait for the current binned chart, or enable phase binning.",
    };
  const expected = reference.expected;
  const comparison = {
    time: compareDebugColumn(stage.columns.time, expected.time, 1e-12),
    flux: compareDebugColumn(stage.columns.flux, expected.flux, 5e-8),
    fluxError: compareDebugColumn(stage.columns.fluxError, expected.fluxError, 3e-12),
  };
  return {
    status: Object.values(comparison).every((column) => column.pass) ? "pass" : "fail",
    source: reference.source,
    versions: reference.versions,
    columns: comparison,
  };
}

export function debugSnapshot(reading: DebugReading, includeArrays = false) {
  const dataset = selectActiveDataset(reading.store.getSnapshot());
  const activeLayer = reading.store.getLayerSnapshot(dataset?.id ?? null).activeLayer;
  const observed = reading.observed;
  return debugJson({
    schemaVersion: 1,
    capturedAt: new Date().toISOString(),
    status: debugStatus(reading),
    source: reading.file,
    saved: dataset
      ? {
          datasetId: dataset.id,
          fileName: dataset.file.name,
          activeLayerId: dataset.activeLayerId,
          hiddenLayers: dataset.hiddenLayers,
          outlierLayers: dataset.outlierLayers,
          analysis: dataset.analysis,
          layers: dataset.layers,
          layerOverrides: dataset.layerOverrides,
        }
      : null,
    observation: dataset?.observation
      ? {
          target: dataset.observation.target,
          metadata: dataset.observation.metadata,
          timeLabel: dataset.observation.timeLabel,
          timeUnit: dataset.observation.timeUnit,
        }
      : null,
    activeLayer: activeLayer
      ? {
          id: activeLayer.id,
          label: activeLayer.label,
          unit: activeLayer.unit,
          origin: activeLayer.origin,
          status: activeLayer.data.status,
        }
      : null,
    analysis: {
      status: reading.analysis.status,
      ...(reading.analysis.status === "ready"
        ? { provenance: reading.analysis.provenance, preprocessing: reading.analysis.preprocessing }
        : {}),
    },
    stages: Object.fromEntries(
      Object.entries(debugStages(reading)).map(([name, stage]) => [
        name,
        {
          sourcePath: stage.sourcePath,
          summary: Object.fromEntries(
            Object.entries(stage.columns).map(([key, values]) => [key, numericSummary(values)]),
          ),
          ...(includeArrays ? { columns: stage.columns } : {}),
        },
      ]),
    ),
    folding: observed.fold?.result
      ? {
          execution: observed.fold.result.execution,
          period: observed.fold.result.folded.period,
          epoch: observed.fold.result.folded.epoch,
          binMinutes: observed.fold.request?.binMinutes,
          ...(includeArrays && observed.fold.result.binned
            ? {
                binLineage: {
                  memberOffsets: observed.fold.result.binned.memberOffsets,
                  memberSourceIndices: observed.fold.result.binned.memberSourceIndices,
                },
              }
            : {}),
        }
      : null,
    display: observed.display
      ? {
          normalizeFlux: observed.display.normalizeFlux,
          sourcePath: "FluxCharts.normalize (local display state)",
          layerIds: observed.display.curves.map((curve) => curve.id),
        }
      : null,
    lightCurve: observed.lightCurve
      ? {
          ...observed.lightCurve,
          series: observed.lightCurve.series.map((series) => ({
            id: series.id,
            line: series.line,
            visibleRows: series.points.length,
            ...(includeArrays ? { pointsBeforeDrawingDecimation: series.points } : {}),
          })),
        }
      : null,
    charts: [...observed.charts.values()].map((chart) => ({
      title: chart.title,
      mode: chart.mode,
      width: chart.width,
      height: chart.height,
      filters: chart.filters,
      xDomain: chart.xDomain,
      yDomain: chart.yDomain,
      sourceRows: chart.sourceX.length,
      filteredRows: chart.x.length,
      drawnRows: chart.points.filter((point) => point.y !== null).length,
      ...(includeArrays ? { filteredSourceRows: chart.rows, points: chart.points } : {}),
    })),
    reference: compareDebugReference(reading),
    nonfiniteEncoding:
      "Numeric NaN, Infinity and -Infinity are strings with those exact names. Arrays are JSON number arrays; sourceIndices remain observation cadence indices.",
  });
}

export function debugRows(reading: DebugReading, name: DebugStageName, offset = 0, limit = 20) {
  if (
    !Number.isInteger(offset) ||
    offset < 0 ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > 2000
  )
    throw new Error("Use a nonnegative integer offset and a limit from 1 to 2000.");
  const stage = debugStages(reading)[name];
  if (!stage) throw new Error(`Stage ${name} is unavailable for the current worker result.`);
  const count = stage.columns.time.length;
  return debugJson({
    sourcePath: stage.sourcePath,
    totalRows: count,
    offset,
    rows: Array.from({ length: Math.max(0, Math.min(limit, count - offset)) }, (_, i) => ({
      row: offset + i,
      ...Object.fromEntries(
        Object.entries(stage.columns).map(([key, values]) => [key, values[offset + i]]),
      ),
    })),
  });
}

export async function fingerprintDebugFile(file: File): Promise<DebugFileIdentity> {
  let bytes = new Uint8Array(await file.arrayBuffer());
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const buffer = await new Response(
      file.stream().pipeThrough(new DecompressionStream("gzip")),
    ).arrayBuffer();
    bytes = new Uint8Array(buffer);
  }
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return {
    name: file.name,
    size: file.size,
    sha256: Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join(""),
  };
}

export function debugChartRows(reading: DebugReading, title: string, offset = 0, limit = 20) {
  if (
    !Number.isInteger(offset) ||
    offset < 0 ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > 2000
  )
    throw new Error("Use a nonnegative integer offset and a limit from 1 to 2000.");
  const chart = reading.observed.charts.get(title);
  if (!chart) throw new Error(`Chart ${title} is not mounted.`);
  return debugJson({
    sourcePath: "AnalysisChart.points",
    title,
    totalPoints: chart.points.length,
    offset,
    points: chart.points.slice(offset, offset + limit).map((point) => {
      const sourceRow = chart.rows?.[point.index] ?? point.index;
      return {
        ...point,
        filteredRow: point.index,
        sourceRow,
        ...(chart.yError ? { fluxError: chart.yError[sourceRow] } : {}),
      };
    }),
  });
}
