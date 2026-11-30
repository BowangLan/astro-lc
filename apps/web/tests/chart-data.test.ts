import { expect, test } from "bun:test";
import {
  chartAxisDomain,
  emptyChartFilters,
  matchingChartRows,
  matchesAxisFilter,
  parseAxisFilter,
} from "../src/features/studio/model/chart-data";
import {
  brightnessChartData,
  cadenceChartData,
  histogramChartData,
  numericChartData,
  pixelChartData,
} from "../src/features/studio/model/chart-data-adapters";
import {
  analysisPointIndexForKey,
  nearestAnalysisPoint,
} from "../src/features/studio/model/analysis-chart-selection";

const x = Float64Array.of(1, 2, 3, 4, 5);
const y = Float64Array.of(-2, 0, 10, 0, 20);
const data = numericChartData(x, y, "Period (days)", "Power");

test("blank, zero, negative, exponential and equal bounds are valid; reversed/nonfinite bounds are rejected", () => {
  expect(parseAxisFilter(" ", "")).toEqual({ min: undefined, max: undefined });
  expect(parseAxisFilter("-2e-3", "0")).toEqual({ min: -0.002, max: 0 });
  expect(parseAxisFilter("0", "0")).toEqual({ min: 0, max: 0 });
  for (const bounds of [
    ["2", "1"],
    ["NaN", ""],
    ["", "Infinity"],
    ["no", "1"],
  ])
    expect(typeof parseAxisFilter(bounds[0], bounds[1])).toBe("string");
});

test("inclusive X and Y bounds intersect and retain original trial indices", () => {
  const rows = matchingChartRows(data, { x: { min: 2, max: 4 }, y: { max: 0 } });
  expect(rows).toEqual([1, 3]);
  expect(rows![analysisPointIndexForKey("End", null, rows!.length)!]).toBe(3);
  // Filtering changes the visible row number, never the index into the source period array.
  const visibleX = Float64Array.from(rows!, (row) => x[row]);
  const visibleY = Float64Array.from(rows!, (row) => y[row]);
  const picked = nearestAnalysisPoint(visibleX, visibleY, 4, 0, 10, 10);
  expect(rows![picked]).toBe(3);
  expect(data.x.valueAt(rows![picked])).toBe(4);
  expect(x).toEqual(Float64Array.of(1, 2, 3, 4, 5));
});

test("no bounds avoids allocating rows and clearing one axis keeps the other axis active", () => {
  expect(matchingChartRows(data, emptyChartFilters)).toBeNull();
  expect(matchingChartRows(data, { x: {}, y: { min: 0, max: 0 } })).toEqual([1, 3]);
  expect(matchingChartRows(data, { x: { min: 100 }, y: {} })).toEqual([]);
});

test("an active bound excludes missing or infinite values; unfiltered raw data keeps them inspectable", () => {
  const missing = numericChartData(
    Float64Array.of(1, NaN, 3),
    Float64Array.of(NaN, 2, Infinity),
    "X",
    "Y",
  );
  expect(missing.rowCount).toBe(3);
  expect(Number.isNaN(missing.columns[1].valueAt(0))).toBe(true);
  expect(matchingChartRows(missing, { x: {}, y: { min: 0 } })).toEqual([1]);
  expect(matchesAxisFilter(Infinity, { max: 5 })).toBe(false);
});

test("empty and equal-bound drawing domains stay finite and nonzero", () => {
  for (const [values, filter] of [
    [[], {}],
    [[], { min: 7 }],
    [[], { max: -3 }],
    [[], { min: 2, max: 2 }],
    [[5], {}],
  ] as const) {
    const domain = chartAxisDomain(values, filter);
    expect(domain.every(Number.isFinite)).toBe(true);
    expect(domain[1]).toBeGreaterThan(domain[0]);
  }
  expect(chartAxisDomain([0, 5], { min: 10 })[0]).toBe(10);
  expect(chartAxisDomain([0, 5], { max: -10 })[1]).toBe(-10);
  expect(chartAxisDomain([1, 2, 3], { min: 1, max: 3 }, 0.1)).toEqual([1, 3]);
});

test("multi-layer raw data preserves full precision, series labels and original cadence indices", () => {
  const flux = 1.1234567890123457;
  const input = cadenceChartData(
    [
      { id: "empty-before", points: [] },
      { id: "sap", label: "SAP", points: [{ index: 12, time: 0, flux }] },
      { id: "empty-between", points: [] },
      { id: "pld", label: "PLD", points: [{ index: 32, time: 4, flux: 0 }] },
      { id: "empty-after", points: [] },
    ],
    "Time",
    "Flux",
  );
  expect(input.rowCount).toBe(2);
  expect(input.columns.map((column) => column.valueAt(0))).toEqual(["SAP", 12, 0, flux]);
  expect(input.columns.map((column) => column.valueAt(1))).toEqual(["PLD", 32, 4, 0]);
  expect(matchingChartRows(input, { x: {}, y: { min: 0, max: 0 } })).toEqual([1]);
  expect(cadenceChartData([], "Time", "Flux").rowCount).toBe(0);
});

test("folded-flux inspection retains original time and cadence lineage", () => {
  const originalTime = Float64Array.of(100, 101, 99);
  const sourceIndices = Uint32Array.of(10, 12, 8);
  const folded = numericChartData(
    Float64Array.of(-0.5, 0, 0.5),
    Float64Array.of(5, 6, 7),
    "Phase",
    "Flux",
    [
      { key: "time", label: "Observation time", valueAt: (row) => originalTime[row] },
      { key: "cadence", label: "Cadence", valueAt: (row) => sourceIndices[row] },
    ],
  );
  const rows = matchingChartRows(folded, { x: { min: 0.5 }, y: {} });
  expect(rows).toEqual([2]);
  expect(folded.columns.map((column) => column.valueAt(rows![0]))).toEqual([0.5, 7, 99, 8]);
});

test("spatial pixel filters use one-based columns/rows without changing source flux", () => {
  const pixels = Float32Array.of(0, 1, 2, 3, 4, NaN);
  const image = pixelChartData(pixels, 3, "e-/s", new Set([1, 4]));
  expect(matchingChartRows(image, { x: { min: 2, max: 2 }, y: { min: 2 } })).toEqual([4]);
  expect(image.columns.map((column) => column.valueAt(0))).toEqual([0, 1, 1, 0, 0]);
  expect(image.columns.map((column) => column.valueAt(2))).toEqual([2, 3, 1, 2, 0]);
  expect(image.columns.map((column) => column.valueAt(4))).toEqual([4, 2, 2, 4, 4]);
  expect(image.rowCount).toBe(6);
});

test("brightness ranks keep original spatial pixel identity after sorting and filtering", () => {
  const brightness = brightnessChartData(
    [
      { value: -2, index: 5 },
      { value: 0, index: 2 },
      { value: 10, index: 0 },
    ],
    3,
    null,
  );
  expect(matchingChartRows(brightness, { x: { min: 2 }, y: { max: 0 } })).toEqual([1]);
  expect(brightness.columns.map((column) => column.valueAt(1))).toEqual([2, 2, 3, 1, 0]);
});

test("histogram filters act on bin centers and counts without rebucketing the source", () => {
  const bins = [
    { lower: 1, center: 2, upper: 3, count: 5 },
    { lower: 3, center: 4, upper: 5, count: 9 },
  ];
  const histogram = histogramChartData(bins, "Flux");
  expect(matchingChartRows(histogram, { x: { min: 3 }, y: { max: 9 } })).toEqual([1]);
  expect(histogram.columns.map((column) => column.valueAt(1))).toEqual([3, 5, 4, 9]);
  expect(histogram.rowCount).toBe(2);
  expect(bins[0].count).toBe(5);
});
