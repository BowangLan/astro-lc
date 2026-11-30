import type { AstroExecutionProvenance } from "../../../lib/astro/engine/astro-engine-types";
import type { LightCurveData } from "../../../lib/lightcurve/light-curve-data";
import type { FitsObservation } from "../model/fits";
import { apertureKey } from "../workers/pld-worker-protocol";
import type { PldWorkerRequest, PldWorkerResponse } from "../workers/pld-worker-protocol";

export type PldCurveState =
  | { status: "pending" }
  | {
      status: "ready";
      flux: Float64Array;
      fluxError?: Float64Array;
      warnings?: readonly string[];
      curve?: LightCurveData;
      execution?: readonly AstroExecutionProvenance[];
    }
  | { status: "unavailable"; message: string };

export interface PldWorker {
  onmessage: ((event: MessageEvent<PldWorkerResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  postMessage(message: PldWorkerRequest): void;
  terminate(): void;
}

const cacheLimit = 24;
export const emptyPldCurves: ReadonlyMap<string, PldCurveState> = new Map();

/** One worker owns a single pixel cube; only small aperture requests cross it after initialization. */
export class PldApertureStore {
  private worker: PldWorker | null = null;
  private active: { id: number; key: string } | null = null;
  private sequence = 0;
  private generation = 0;
  private listeners = new Set<() => void>();
  private desired = new Map<string, readonly number[]>();
  private snapshot: ReadonlyMap<string, PldCurveState> = emptyPldCurves;

  constructor(
    private observation: FitsObservation,
    private createWorker: () => PldWorker = () =>
      new Worker(new URL("../workers/pld.worker.ts", import.meta.url), { type: "module" }),
  ) {}

  getSnapshot = () => this.snapshot;

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  /** The first aperture has priority (the currently edited preview, if any). */
  request(apertures: readonly (readonly number[])[]) {
    this.desired = new Map(
      apertures.filter((pixels) => pixels.length).map((pixels) => [apertureKey(pixels), pixels]),
    );
    const next = new Map(this.snapshot);
    for (const [key, state] of next) {
      if (state.status === "pending" && !this.desired.has(key)) next.delete(key);
    }
    for (const key of this.desired.keys()) {
      if (!next.has(key)) next.set(key, { status: "pending" });
    }
    this.publish(next);
    this.dispatch();
  }

  close() {
    this.generation++;
    this.worker?.terminate();
    this.worker = null;
    this.active = null;
    // Strict Mode can reconnect this store. Completed cached results remain valid.
    this.snapshot = new Map([...this.snapshot].filter(([, state]) => state.status !== "pending"));
  }

  private publish(next: Map<string, PldCurveState>) {
    // Keep requested layers even if there are more than the cache budget.
    for (const key of next.keys()) {
      if (next.size <= Math.max(cacheLimit, this.desired.size)) break;
      if (!this.desired.has(key) && key !== this.active?.key) next.delete(key);
    }
    this.snapshot = next;
    for (const listener of this.listeners) listener();
  }

  private dispatch() {
    if (this.active) return;
    const request = [...this.desired].find(([key]) => this.snapshot.get(key)?.status === "pending");
    if (!request) return;
    const [key, pixels] = request;
    try {
      if (!this.worker) {
        const generation = this.generation;
        this.worker = this.createWorker();
        this.worker.onmessage = ({ data }) => {
          if (
            generation !== this.generation ||
            data.id !== this.active?.id ||
            data.key !== this.active.key
          )
            return;
          this.active = null;
          if (this.desired.has(data.key)) {
            const next = new Map(this.snapshot);
            next.delete(data.key);
            next.set(
              data.key,
              data.type === "result"
                ? {
                    status: "ready",
                    flux: data.flux,
                    fluxError: data.fluxError,
                    curve: data.curve,
                    execution: data.execution,
                    warnings: data.warnings,
                  }
                : { status: "unavailable", message: data.message },
            );
            this.publish(next);
          }
          this.dispatch();
        };
        this.worker.onerror = () => {
          if (generation === this.generation)
            this.fail("The browser could not finish PLD correction.");
        };
        // Clone the pixel cube once; preserve the main-thread arrays for pixel inspection.
        this.worker.postMessage({
          type: "initialize",
          observation: { ...this.observation, series: [] },
        });
      }
      this.active = { id: ++this.sequence, key };
      this.worker.postMessage({ type: "extract", ...this.active, pixels });
    } catch (error) {
      this.fail(error instanceof Error ? error.message : "PLD could not start.");
    }
  }

  private fail(message: string) {
    this.close();
    const next = new Map(this.snapshot);
    for (const key of this.desired.keys()) {
      if (next.get(key)?.status !== "ready") next.set(key, { status: "unavailable", message });
    }
    this.publish(next);
  }
}
