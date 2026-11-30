import type {
  FluxInput,
  PeriodSearchOptions,
  PeriodSearchResult,
} from "@/lib/periodogram/period-search/period-search-types";
import type {
  PeriodAnalysisRequest,
  PeriodAnalysisResponse,
} from "../workers/period-analysis-protocol";

export type PeriodAnalysisSnapshot =
  | { status: "idle" }
  | { status: "pending" }
  | { status: "ready"; result: PeriodSearchResult }
  | { status: "error"; message: string };
export interface PeriodAnalysisWorker {
  onmessage: ((event: MessageEvent<PeriodAnalysisResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror?: ((event: MessageEvent) => void) | null;
  postMessage(message: PeriodAnalysisRequest): void;
  terminate(): void;
}
export const idlePeriodAnalysis: PeriodAnalysisSnapshot = { status: "idle" };

/** Context-owned per-dataset job. Replacing inputs terminates obsolete computation. */
export class PeriodAnalysisStore {
  private snapshot: PeriodAnalysisSnapshot = idlePeriodAnalysis;
  private listeners = new Set<() => void>();
  private worker: PeriodAnalysisWorker | null = null;
  private input: FluxInput | null = null;
  private options: PeriodSearchOptions | null = null;
  private generation = 0;
  constructor(
    private createWorker: () => PeriodAnalysisWorker = () =>
      new Worker(new URL("../workers/period-analysis.worker.ts", import.meta.url), {
        type: "module",
      }),
  ) {}
  getSnapshot = () => this.snapshot;
  matches(input: FluxInput | null, options: PeriodSearchOptions) {
    return this.input === input && this.options === options;
  }
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
  private publish(snapshot: PeriodAnalysisSnapshot) {
    this.snapshot = snapshot;
    for (const listener of this.listeners) listener();
  }
  request(input: FluxInput | null, options: PeriodSearchOptions): boolean {
    if (this.input === input && this.options === options) return false;
    this.input = input;
    this.options = options;
    this.worker?.terminate();
    this.worker = null;
    const id = ++this.generation;
    if (!input) {
      this.publish(idlePeriodAnalysis);
      return true;
    }
    this.publish({ status: "pending" });
    try {
      const worker = this.createWorker();
      this.worker = worker;
      const finish = (snapshot: PeriodAnalysisSnapshot) => {
        if (id !== this.generation) return;
        worker.terminate();
        this.worker = null;
        this.publish(snapshot);
      };
      worker.onmessage = ({ data }) => {
        if (data.id !== id) return;
        finish(
          "error" in data
            ? { status: "error", message: data.error }
            : { status: "ready", result: data.result },
        );
      };
      worker.onerror = () =>
        finish({ status: "error", message: "The browser could not complete the period search." });
      worker.onmessageerror = () =>
        finish({
          status: "error",
          message: "The browser could not read the period search response.",
        });
      worker.postMessage({ id, input, options });
    } catch (error) {
      this.worker?.terminate();
      this.worker = null;
      this.publish({
        status: "error",
        message: error instanceof Error ? error.message : "Could not start period search.",
      });
    }
    return true;
  }
  close() {
    this.generation++;
    this.worker?.terminate();
    this.worker = null;
    this.input = null;
    this.options = null;
    this.publish(idlePeriodAnalysis);
  }
}
