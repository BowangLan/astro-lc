import type { AstroExecutionProvenance } from "../../../lib/astro/engine/astro-engine-types";
import type { LightCurveData } from "../../../lib/lightcurve/light-curve-data";
import type { FitsObservation } from "../model/fits";
import { layerConfigCacheKey } from "../model/light-curve-layer";
import type { ActiveLayerConfig } from "../model/light-curve-layer";
import type { LayerWorkerRequest, LayerWorkerResponse } from "../workers/layer-extraction-protocol";

export type LayerCurveState =
  | { status: "pending" }
  | {
      status: "ready";
      flux: Float64Array;
      fluxError?: Float64Array;
      curve?: LightCurveData;
      execution?: readonly AstroExecutionProvenance[];
      warnings?: readonly string[];
      aperturePixels?: readonly number[];
    }
  | { status: "unavailable"; message: string };

export interface LayerExtractionWorker {
  onmessage: ((event: MessageEvent<LayerWorkerResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror?: ((event: MessageEvent) => void) | null;
  postMessage(message: LayerWorkerRequest): void;
  terminate(): void;
}

const cacheLimit = 32;
export const emptyLayerCurves: ReadonlyMap<string, LayerCurveState> = new Map();

/** One worker owns a single decoded observation; only compact layer configs cross it after init. */
export class LayerExtractionStore {
  private worker: LayerExtractionWorker | null = null;
  private active: { id: number; key: string } | null = null;
  private sequence = 0;
  private generation = 0;
  private listeners = new Set<() => void>();
  private desired = new Map<string, ActiveLayerConfig>();
  private snapshot: ReadonlyMap<string, LayerCurveState> = emptyLayerCurves;

  constructor(
    private observation: FitsObservation,
    private createWorker: () => LayerExtractionWorker = () =>
      new Worker(new URL("../workers/layer-extraction.worker.ts", import.meta.url), {
        type: "module",
      }),
  ) {}

  getSnapshot = () => this.snapshot;

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  /** First config in the array gets priority (e.g., an active aperture preview). */
  request(configs: readonly ActiveLayerConfig[]) {
    this.desired = new Map(configs.map((config) => [layerConfigCacheKey(config), config]));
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
    this.snapshot = new Map([...this.snapshot].filter(([, state]) => state.status !== "pending"));
  }

  private publish(next: Map<string, LayerCurveState>) {
    for (const key of next.keys()) {
      if (next.size <= Math.max(cacheLimit, this.desired.size)) break;
      if (!this.desired.has(key) && key !== this.active?.key) next.delete(key);
    }
    this.snapshot = next;
    for (const listener of this.listeners) listener();
  }

  private dispatch() {
    if (this.active) return;
    const entry = [...this.desired].find(([key]) => this.snapshot.get(key)?.status === "pending");
    if (!entry) return;
    const [key, config] = entry;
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
                    aperturePixels: data.aperturePixels,
                  }
                : { status: "unavailable", message: data.message },
            );
            this.publish(next);
          }
          this.dispatch();
        };
        this.worker.onerror = (event) => {
          if (generation === this.generation) {
            const detail = event?.message ? ` (${event.message})` : "";
            console.error("Layer extraction worker error:", event);
            this.fail(`The browser could not finish extracting this light curve layer${detail}.`);
          }
        };
        this.worker.onmessageerror = (event) => {
          if (generation === this.generation) {
            console.error("Layer extraction worker message error:", event);
            this.fail("The browser could not deserialize the layer extraction response.");
          }
        };
        // Include series only when needed (1D LC files); TPF pixel cubes stay cloned once.
        const needsSeries = this.observation.pixelFrames === null;
        this.worker.postMessage({
          type: "initialize",
          observation: needsSeries ? this.observation : { ...this.observation, series: [] },
        });
      }
      this.active = { id: ++this.sequence, key };
      this.worker.postMessage({ type: "extract", ...this.active, config });
    } catch (error) {
      this.fail(error instanceof Error ? error.message : "Layer extraction could not start.");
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
