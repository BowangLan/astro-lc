import type { AstroExecutionProvenance } from "@/lib/astro/engine/astro-engine-types";
import type { FluxInput } from "../../../lib/lightcurve/light-curve-data";
import type { PeriodAnalysisTrace } from "../computation/period-computation";
import type {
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
  | {
      status: "ready";
      result: PeriodSearchResult;
      provenance?: AstroExecutionProvenance;
      preprocessing?: readonly AstroExecutionProvenance[];
      trace?: PeriodAnalysisTrace;
    }
  | { status: "error"; message: string };
export interface PeriodAnalysisWorker {
  onmessage: ((event: MessageEvent<PeriodAnalysisResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror?: ((event: MessageEvent) => void) | null;
  postMessage(message: PeriodAnalysisRequest): void;
  terminate(): void;
}
export const idlePeriodAnalysis: PeriodAnalysisSnapshot = { status: "idle" };

/** Reuses an idle runtime; replacing an active job terminates obsolete computation. */
export class PeriodAnalysisStore {
  private snapshot: PeriodAnalysisSnapshot = idlePeriodAnalysis;
  private listeners = new Set<() => void>();
  private worker: PeriodAnalysisWorker | null = null;
  private input: FluxInput | null = null;
  private options: PeriodSearchOptions | null = null;
  private generation = 0;
  private activeId: number | null = null;
  private notificationDepth = 0;
  private notificationPending = false;
  constructor(
    private createWorker: () => PeriodAnalysisWorker = () =>
      new Worker(new URL("../workers/period-analysis.worker.ts", import.meta.url), {
        type: "module",
      }),
    private captureStages = false,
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
    this.notificationPending = true;
    this.notify();
  }
  private notify() {
    if (this.notificationDepth || !this.notificationPending) return;
    this.notificationPending = false;
    for (const listener of this.listeners) listener();
  }
  /** Commit every affected dataset before any subscriber can observe the transaction. */
  deferNotifications(): () => void {
    this.notificationDepth++;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.notificationDepth--;
      this.notify();
    };
  }
  request(input: FluxInput | null, options: PeriodSearchOptions): boolean {
    if (this.matches(input, options) && this.snapshot.status !== "error") return false;
    this.input = input;
    this.options = options;
    const id = ++this.generation;
    // A synchronous WASM calculation cannot receive a cancellation message while busy.
    // Termination cancels that calculation; successful idle runtimes stay warm.
    if (this.activeId !== null || !input) this.stopWorker();
    if (!input) {
      this.publish(idlePeriodAnalysis);
      return true;
    }
    this.activeId = id;
    this.publish({ status: "pending" });
    if (this.activeId !== id) return true;
    try {
      const worker = this.worker ?? this.startWorker();
      worker.postMessage({
        id,
        input,
        options,
        ...(this.captureStages ? { captureStages: true } : {}),
      });
    } catch (error) {
      this.stopWorker();
      this.publish({
        status: "error",
        message: error instanceof Error ? error.message : "Could not start period search.",
      });
    }
    return true;
  }
  private startWorker() {
    const worker = this.createWorker();
    this.worker = worker;
    worker.onmessage = ({ data }) => {
      if (this.worker !== worker || this.activeId !== data.id) return;
      this.activeId = null;
      if ("error" in data) {
        this.stopWorker();
        this.publish({ status: "error", message: data.error });
      } else {
        this.publish({
          status: "ready",
          result: data.result,
          provenance: data.provenance,
          preprocessing: data.preprocessing,
          ...(data.trace ? { trace: data.trace } : {}),
        });
      }
    };
    const fail = (message: string) => {
      if (this.worker !== worker) return;
      const wasActive = this.activeId !== null;
      this.stopWorker();
      if (wasActive) this.publish({ status: "error", message });
    };
    worker.onerror = () => fail("The browser could not complete the period search.");
    worker.onmessageerror = () => fail("The browser could not read the period search response.");
    return worker;
  }
  private stopWorker() {
    this.worker?.terminate();
    this.worker = null;
    this.activeId = null;
  }
  close() {
    this.generation++;
    this.stopWorker();
    this.input = null;
    this.options = null;
    this.publish(idlePeriodAnalysis);
  }
}
