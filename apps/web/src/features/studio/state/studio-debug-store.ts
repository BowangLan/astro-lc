import type { FoldedFluxRequest, FoldedFluxResult } from "../computation/folded-flux-computation";
import type { AnalysisChartPoint } from "../model/analysis-chart-data";
import type { ChartFilters } from "../model/chart-data";
import type { LayerChartSeries } from "../model/layer-chart-data";
import type { Cadence } from "../model/layer-cadences";

export interface DebugDisplayRecord {
  normalizeFlux: boolean;
  curves: readonly LayerChartSeries[];
}
export interface DebugLightCurveRecord {
  width: number;
  height: number;
  filters: ChartFilters;
  zoom: [number, number] | null;
  xDomain: [number, number];
  yDomain: [number, number];
  series: readonly { id: string; points: readonly Cadence[]; line: boolean }[];
}

export interface DebugChartRecord {
  title: string;
  mode: "line" | "scatter";
  width: number;
  sourceX: Float64Array;
  height: number;
  sourceY: Float64Array;
  yError?: Float64Array;
  x: Float64Array;
  y: Float64Array;
  rows: number[] | null;
  points: readonly AnalysisChartPoint[];
  filters: ChartFilters;
  xDomain: [number, number];
  yDomain: [number, number];
}
export interface DebugFoldRecord {
  request: FoldedFluxRequest | null;
  result: FoldedFluxResult | null;
  error: string | null;
  pending: boolean;
}

/** Context-scoped observations of the actual UI; no scientific computation lives here. */
export class StudioDebugStore {
  private snapshot: {
    charts: ReadonlyMap<string, DebugChartRecord>;
    fold: DebugFoldRecord | null;
    display: DebugDisplayRecord | null;
    lightCurve: DebugLightCurveRecord | null;
  } = { charts: new Map(), fold: null, display: null, lightCurve: null };
  private listeners = new Set<() => void>();
  getSnapshot = () => this.snapshot;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
  private publish() {
    for (const listener of this.listeners) listener();
  }
  recordChart(record: DebugChartRecord) {
    this.snapshot = {
      ...this.snapshot,
      charts: new Map(this.snapshot.charts).set(record.title, record),
    };
    this.publish();
    return () => {
      if (this.snapshot.charts.get(record.title) !== record) return;
      const charts = new Map(this.snapshot.charts);
      charts.delete(record.title);
      this.snapshot = { ...this.snapshot, charts };
      this.publish();
    };
  }
  recordFold(fold: DebugFoldRecord) {
    this.snapshot = { ...this.snapshot, fold };
    this.publish();
    return () => {
      if (this.snapshot.fold !== fold) return;
      this.snapshot = { ...this.snapshot, fold: null };
      this.publish();
    };
  }
  recordDisplay(display: DebugDisplayRecord) {
    this.snapshot = { ...this.snapshot, display };
    this.publish();
    return () => {
      if (this.snapshot.display !== display) return;
      this.snapshot = { ...this.snapshot, display: null };
      this.publish();
    };
  }
  recordLightCurve(lightCurve: DebugLightCurveRecord) {
    this.snapshot = { ...this.snapshot, lightCurve };
    this.publish();
    return () => {
      if (this.snapshot.lightCurve !== lightCurve) return;
      this.snapshot = { ...this.snapshot, lightCurve: null };
      this.publish();
    };
  }
}
