import type { FitsObservation } from "../model/fits";
import { analysisFluxInput } from "../model/period-analysis";
import { processLayerFlux, resolveLayerDefinitions } from "../model/layer-snapshot";
import type {
  LayerExtractionResult,
  LayerSnapshot,
  LayerSnapshotData,
  LayerSnapshotInputs,
  RawLayerFlux,
} from "../model/layer-snapshot";
import type { FluxInput } from "@/lib/lightcurve/light-curve-data";

export interface PreparedLayerInput {
  curve: FluxInput | null;
  error?: string;
}

export interface DatasetLayerSnapshot {
  layers: readonly LayerSnapshot[];
  activeLayer: LayerSnapshot | null;
  visibleLayerCount: number;
  preview: LayerSnapshot | null;
}

export const emptyDatasetLayers: DatasetLayerSnapshot = {
  layers: [],
  activeLayer: null,
  visibleLayerCount: 0,
  preview: null,
};
export const emptyAnalysisInput: PreparedLayerInput = { curve: null };

/** Updated at store commit boundaries. Getters never compute or publish. */
export class LayerSnapshotCache {
  private snapshot: DatasetLayerSnapshot = emptyDatasetLayers;
  private entries = new Map<string, { dependencies: readonly unknown[]; layer: LayerSnapshot }>();
  private pixels = new Map<number, RawLayerFlux>();
  private analysisInputs = new WeakMap<LayerSnapshotData, PreparedLayerInput>();

  constructor(private observation: FitsObservation) {}

  getSnapshot = () => this.snapshot;

  getAnalysisInput(): PreparedLayerInput {
    const data = this.snapshot.activeLayer?.data;
    return data ? (this.analysisInputs.get(data) ?? emptyAnalysisInput) : emptyAnalysisInput;
  }

  update(inputs: LayerSnapshotInputs, extracted: ReadonlyMap<string, LayerExtractionResult>) {
    const definitions = resolveLayerDefinitions(
      this.observation,
      inputs,
      extracted,
      this.pixelFlux,
    );
    const nextIds = new Set(definitions.map((definition) => definition.id));
    for (const id of this.entries.keys()) if (!nextIds.has(id)) this.entries.delete(id);
    for (const index of this.pixels.keys())
      if (!inputs.selectedPixels.has(index)) this.pixels.delete(index);
    const resolved = definitions.map(({ result, ...metadata }) => {
      const previous = this.entries.get(metadata.id);
      const dependencies = [
        this.observation.time,
        this.observation.quality?.flags,
        metadata.extractionKey,
        metadata.unit,
        result.status,
        result.status === "ready" ? result.flux : null,
        result.status === "ready" ? result.fluxError : null,
        result.status === "unavailable" ? result.message : null,
        inputs.hideFlagged,
        inputs.qualityBitmask,
        metadata.removeOutliers,
      ];
      let data = previous?.layer.data;
      if (!previous || !sameItems(previous.dependencies, dependencies)) {
        data =
          result.status === "ready"
            ? processLayerFlux(
                this.observation,
                result,
                inputs.hideFlagged,
                metadata.removeOutliers,
                inputs.qualityBitmask,
              )
            : result.status === "unavailable"
              ? { status: "unavailable", message: result.message }
              : { status: "pending" };
        if (data.status === "ready") {
          data.processed.curve.fluxUnit = metadata.unit;
          let input: PreparedLayerInput;
          try {
            input = { curve: analysisFluxInput(data.processed.curve, this.observation) };
          } catch (error) {
            input = {
              curve: null,
              error: error instanceof Error ? error.message : "Could not prepare flux.",
            };
          }
          this.analysisInputs.set(data, input);
        }
      }
      const candidate: LayerSnapshot = { ...metadata, data: data! };
      const layer =
        previous && sameMetadata(previous.layer, candidate) ? previous.layer : candidate;
      this.entries.set(metadata.id, { dependencies, layer });
      return layer;
    });
    const preview = resolved.find((layer) => layer.origin === "preview") ?? null;
    let layers = resolved.filter((layer) => layer.origin !== "preview");
    if (sameItems(this.snapshot.layers, layers)) layers = this.snapshot.layers as LayerSnapshot[];
    const activeLayer = layers.find((layer) => layer.id === inputs.activeLayerId) ?? null;
    const visibleLayerCount = layers.filter((layer) => layer.visible).length;
    if (
      layers === this.snapshot.layers &&
      activeLayer === this.snapshot.activeLayer &&
      preview === this.snapshot.preview &&
      visibleLayerCount === this.snapshot.visibleLayerCount
    )
      return;
    this.snapshot = { layers, activeLayer, visibleLayerCount, preview };
  }

  private pixelFlux = (index: number): RawLayerFlux => {
    let raw = this.pixels.get(index);
    if (raw) return raw;
    const frames = this.observation.pixelFrames!;
    const size = frames.width * frames.height;
    raw = {
      flux: Float64Array.from(frames.cadenceRows, (row) => frames.values[row * size + index]),
      fluxError: frames.errors
        ? Float64Array.from(frames.cadenceRows, (row) => frames.errors![row * size + index])
        : undefined,
    };
    this.pixels.set(index, raw);
    return raw;
  };
}

function sameItems(previous: readonly unknown[], next: readonly unknown[]) {
  return previous.length === next.length && previous.every((value, index) => value === next[index]);
}

function sameMetadata(previous: LayerSnapshot, next: LayerSnapshot) {
  const { aperture: a, warnings: aw, pixelDisplayMask: am, ...restA } = previous;
  const { aperture: b, warnings: bw, pixelDisplayMask: bm, ...restB } = next;
  return (
    Object.keys(restA).every(
      (key) => restA[key as keyof typeof restA] === restB[key as keyof typeof restB],
    ) &&
    sameItems(aw, bw) &&
    (am === bm || (am !== null && bm !== null && sameItems(am, bm))) &&
    (a === b ||
      (a !== null &&
        b !== null &&
        a.kind === b.kind &&
        a.label === b.label &&
        a.pixelCount === b.pixelCount &&
        (a.pixels === b.pixels ||
          (a.pixels !== null && b.pixels !== null && sameItems(a.pixels, b.pixels)))))
  );
}
