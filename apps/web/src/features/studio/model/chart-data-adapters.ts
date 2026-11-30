import type { Cadence } from "./layer-cadences";
import type { ChartData, ChartDataColumn } from "./chart-data";

export function numericChartData(
  x: Float64Array,
  y: Float64Array,
  xLabel: string,
  yLabel: string,
  extraColumns: readonly ChartDataColumn[] = [],
): ChartData {
  return {
    rowCount: Math.min(x.length, y.length),
    x: { label: xLabel, valueAt: (row) => x[row] },
    y: { label: yLabel, valueAt: (row) => y[row] },
    columns: [
      { key: "x", label: xLabel, valueAt: (row) => x[row] },
      { key: "y", label: yLabel, valueAt: (row) => y[row] },
      ...extraColumns,
    ],
  };
}

export function cadenceChartData(
  series: readonly { id: string; label?: string; points: readonly Cadence[] }[],
  xLabel: string,
  yLabel: string,
): ChartData {
  // Series offsets keep the inspector lazy without duplicating every point into table objects.
  let rowCount = 0;
  const ranges = series.map((item) => {
    const start = rowCount;
    rowCount += item.points.length;
    return { item, start, end: rowCount };
  });
  function at(row: number) {
    let lo = 0;
    let hi = ranges.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (ranges[mid].end <= row) lo = mid + 1;
      else hi = mid;
    }
    const range = ranges[lo];
    return { item: range.item, point: range.item.points[row - range.start] };
  }
  return {
    rowCount,
    x: { label: xLabel, valueAt: (row) => at(row).point.time },
    y: { label: yLabel, valueAt: (row) => at(row).point.flux },
    columns: [
      { key: "series", label: "Series", valueAt: (row) => at(row).item.label ?? at(row).item.id },
      { key: "cadence", label: "Cadence index (0-based)", valueAt: (row) => at(row).point.index },
      { key: "time", label: xLabel, valueAt: (row) => at(row).point.time },
      { key: "flux", label: yLabel, valueAt: (row) => at(row).point.flux },
    ],
  };
}

export function pixelChartData(
  pixels: ArrayLike<number>,
  width: number,
  unit: string | null,
  apertureMask: ReadonlySet<number> | null,
): ChartData {
  return {
    rowCount: pixels.length,
    x: { label: "Column (1-based)", valueAt: (index) => (index % width) + 1 },
    y: { label: "Row (1-based)", valueAt: (index) => Math.floor(index / width) + 1 },
    columns: [
      { key: "index", label: "Pixel index (0-based)", valueAt: (index) => index },
      { key: "column", label: "Column (1-based)", valueAt: (index) => (index % width) + 1 },
      { key: "row", label: "Row (1-based)", valueAt: (index) => Math.floor(index / width) + 1 },
      {
        key: "flux",
        label: unit ? `Source flux (${unit})` : "Source flux",
        valueAt: (index) => pixels[index],
      },
      ...(apertureMask
        ? [
            {
              key: "displayed",
              label: "Flux with aperture applied",
              valueAt: (index: number) => (apertureMask.has(index) ? pixels[index] : 0),
            },
          ]
        : []),
    ],
  };
}

export function brightnessChartData(
  sorted: readonly { value: number; index: number }[],
  width: number,
  unit: string | null,
): ChartData {
  const label = unit ? `Median flux (${unit})` : "Median flux";
  return {
    rowCount: sorted.length,
    x: { label: "Brightness rank (1-based)", valueAt: (row) => row + 1 },
    y: { label, valueAt: (row) => sorted[row].value },
    columns: [
      { key: "rank", label: "Brightness rank (1-based)", valueAt: (row) => row + 1 },
      { key: "pixel", label: "Pixel index (0-based)", valueAt: (row) => sorted[row].index },
      {
        key: "column",
        label: "Column (1-based)",
        valueAt: (row) => (sorted[row].index % width) + 1,
      },
      {
        key: "row",
        label: "Row (1-based)",
        valueAt: (row) => Math.floor(sorted[row].index / width) + 1,
      },
      { key: "flux", label, valueAt: (row) => sorted[row].value },
    ],
  };
}

export function histogramChartData(
  bins: readonly { lower: number; upper: number; center: number; count: number }[],
  fluxLabel: string,
): ChartData {
  return {
    rowCount: bins.length,
    x: { label: fluxLabel, valueAt: (row) => bins[row].center },
    y: { label: "Cadences", valueAt: (row) => bins[row].count },
    columns: [
      { key: "lower", label: "Flux lower bound (inclusive)", valueAt: (row) => bins[row].lower },
      {
        key: "upper",
        label: "Flux upper bound (last bin inclusive)",
        valueAt: (row) => bins[row].upper,
      },
      { key: "center", label: fluxLabel, valueAt: (row) => bins[row].center },
      { key: "count", label: "Cadences", valueAt: (row) => bins[row].count },
    ],
  };
}
