import { expect, test } from "bun:test";
import { analysisChartPoints } from "../src/features/studio/model/analysis-chart-data";
import { nearestAnalysisPoint } from "../src/features/studio/model/analysis-chart-selection";

test("resizing preserves narrow periodogram peaks, troughs, endpoints, and source values", () => {
  const x = Float64Array.from({ length: 20_000 }, (_, index) => index / 1000);
  const y = new Float64Array(x.length).fill(1);
  y[6173] = 50;
  y[6174] = -8;
  for (const width of [240, 500, 1200]) {
    const points = analysisChartPoints(x, y, null, width);
    expect(points.length).toBeLessThan(width * 2 + 4);
    expect(points[0]).toEqual({ index: 0, x: 0, y: 1 });
    expect(points.at(-1)?.index).toBe(x.length - 1);
    expect(points).toContainEqual({ index: 6173, x: 6.173, y: 50 });
    expect(points).toContainEqual({ index: 6174, x: 6.174, y: -8 });
    expect(points.every((point, index) => !index || point.index > points[index - 1].index)).toBe(
      true,
    );
  }
  expect(x[6173]).toBe(6.173);
  expect(y[6173]).toBe(50);
});

test("line gaps survive removed source rows and nonfinite measurements", () => {
  const x = Float64Array.of(1, 2, 4, 5, 6, 7);
  const y = Float64Array.of(10, 20, 40, NaN, 60, 70);
  const points = analysisChartPoints(x, y, [0, 1, 3, 4, 5, 6], 500);
  expect(points.map((point) => [point.x, point.y])).toEqual([
    [1, 10],
    [2, 20],
    [4, null],
    [4, 40],
    [6, null],
    [6, 60],
    [7, 70],
  ]);
  expect(points.filter((point) => point.y !== null).map((point) => point.index)).toEqual([
    0, 1, 2, 4, 5,
  ]);
});

test("sampling keeps the edges of filtered runs instead of connecting across excluded trials", () => {
  const x = Float64Array.from({ length: 10_000 }, (_, index) => index);
  const y = new Float64Array(x.length).fill(1);
  const rows = Array.from(x, (_, index) => (index < 5037 ? index : index + 10));
  const points = analysisChartPoints(x, y, rows, 240);
  const gap = points.findIndex((point) => point.y === null);
  expect(points[gap - 1].index).toBe(5036);
  expect(points[gap]).toEqual({ x: 5037, y: null, index: 5037 });
  expect(points[gap + 1].index).toBe(5037);
});

test("folded samples with duplicate phases retain distinct identities for flux-based picking", () => {
  const x = Float64Array.of(-0.5, 0, 0, 0.5);
  const y = Float64Array.of(1, 0.9, 1.1, 1);
  const points = analysisChartPoints(x, y, null, 320);
  expect(points).toHaveLength(4);
  expect(points[1]).toEqual({ index: 1, x: 0, y: 0.9 });
  expect(points[2]).toEqual({ index: 2, x: 0, y: 1.1 });
  expect(nearestAnalysisPoint(x, y, 0, 1.09, 320, 200)).toBe(2);
});

test("an undrawn sample can still be picked against full-resolution arrays", () => {
  const x = Float64Array.from({ length: 10_000 }, (_, index) => index);
  const y = new Float64Array(x.length).fill(1);
  const points = analysisChartPoints(x, y, null, 240);
  const drawn = new Set(points.map((point) => point.index));
  const index = x.findIndex((_, index) => !drawn.has(index));
  expect(index).toBeGreaterThan(0);
  expect(nearestAnalysisPoint(x, y, x[index], y[index], 1, 1)).toBe(index);
});

test("empty, missing, and constant phase inputs produce finite drawing points", () => {
  expect(analysisChartPoints(new Float64Array(), new Float64Array(), null, 320)).toEqual([]);
  expect(analysisChartPoints(Float64Array.of(NaN), Float64Array.of(Infinity), null, 320)).toEqual(
    [],
  );
  const x = new Float64Array(5000).fill(0);
  const y = Float64Array.from(x, (_, index) => index);
  const points = analysisChartPoints(x, y, null, 320);
  expect(points).toEqual([
    { index: 0, x: 0, y: 0 },
    { index: 4999, x: 0, y: 4999 },
  ]);
});
