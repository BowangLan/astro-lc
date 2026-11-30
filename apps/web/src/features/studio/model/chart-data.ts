/** Full-resolution inputs to one chart, before its local axis filters or drawing decimation. */
export interface ChartDataColumn {
  key: string;
  label: string;
  valueAt: (row: number) => string | number | null | undefined;
}

export interface ChartData {
  rowCount: number;
  columns: readonly ChartDataColumn[];
  x: { label: string; valueAt: (row: number) => number };
  y: { label: string; valueAt: (row: number) => number };
}

export interface ChartAxisFilter {
  min?: number;
  max?: number;
}

export interface ChartFilters {
  x: ChartAxisFilter;
  y: ChartAxisFilter;
}

export const emptyChartFilters: ChartFilters = { x: {}, y: {} };

export function hasAxisFilter(filter: ChartAxisFilter) {
  return filter.min !== undefined || filter.max !== undefined;
}

export function matchesAxisFilter(value: number, filter: ChartAxisFilter) {
  if (!hasAxisFilter(filter)) return true;
  return (
    Number.isFinite(value) &&
    (filter.min === undefined || value >= filter.min) &&
    (filter.max === undefined || value <= filter.max)
  );
}

export function matchesChartFilters(data: ChartData, filters: ChartFilters, row: number) {
  return (
    matchesAxisFilter(data.x.valueAt(row), filters.x) &&
    matchesAxisFilter(data.y.valueAt(row), filters.y)
  );
}

/** Null avoids allocating an identity array for large, unfiltered periodograms. */
export function matchingChartRows(data: ChartData, filters: ChartFilters): number[] | null {
  if (!hasAxisFilter(filters.x) && !hasAxisFilter(filters.y)) return null;
  const rows: number[] = [];
  for (let row = 0; row < data.rowCount; row++) {
    if (matchesChartFilters(data, filters, row)) rows.push(row);
  }
  return rows;
}

export function chartAxisDomain(
  values: ArrayLike<number>,
  filter: ChartAxisFilter,
  padding = 0,
): [number, number] {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) continue;
    min = Math.min(min, values[i]);
    max = Math.max(max, values[i]);
  }
  if (!Number.isFinite(min)) {
    min = filter.min ?? (filter.max !== undefined ? filter.max - 1 : 0);
    max = filter.max ?? min + 1;
  }
  const margin = max > min ? (max - min) * padding : Math.max(Math.abs(min) * 0.005, 0.001);
  const lower = filter.min ?? min - margin;
  const upper = filter.max ?? max + margin;
  if (upper > lower) return [lower, upper];
  // Equal bounds are a valid exact-value filter; the drawing still needs a nonzero domain.
  const span = Math.max(Math.abs(lower) * 0.005, 0.001);
  if (filter.min !== undefined && filter.max === undefined) return [lower, lower + span];
  if (filter.max !== undefined && filter.min === undefined) return [upper - span, upper];
  return [lower - span, lower + span];
}

export function parseAxisFilter(minText: string, maxText: string): ChartAxisFilter | string {
  const min = minText.trim() ? Number(minText) : undefined;
  const max = maxText.trim() ? Number(maxText) : undefined;
  if ((min !== undefined && !Number.isFinite(min)) || (max !== undefined && !Number.isFinite(max)))
    return "Enter finite numbers or leave a bound empty.";
  if (min !== undefined && max !== undefined && min > max)
    return "Minimum must be less than or equal to maximum.";
  return { min, max };
}
