import type { SearchProduct } from "@/features/archive-search/api";
import { evaluateThresholdMask } from "@/lib/photometry/sap/sap-photometry";
import type { FitsObservation } from "../model/fits";
import { LayerExtractionStore } from "./layer-extraction-store";
import { initialHiddenLayers, visibleLayerIds } from "../model/layer-visibility";
import { canonicalPixels, sapPreviewConfig } from "../model/light-curve-layer";
import type { ActiveLayerConfig, LightCurveLayer } from "../model/light-curve-layer";
import { loadFits } from "../workers/load-fits";
import { emptyPixelSelection, selectPixels } from "../model/pixel-selection";
import type { PixelSelection, PixelSelectionMode } from "../model/pixel-selection";
import type { ApertureOrigin, SavedAperture } from "../model/saved-aperture";

import { defaultPeriodAnalysis } from "../model/period-analysis";
import type { PeriodAnalysisSettings } from "../model/period-analysis";
import { PeriodAnalysisStore } from "./period-analysis-store";

export const emptyLayers: readonly LightCurveLayer[] = [];
export const emptyApertures: readonly SavedAperture[] = [];

export interface ApertureDraft {
  /** Present when updating an existing saved aperture; omitted when creating a new one. */
  id?: number;
  name: string;
  pixels: readonly number[];
  origin: ApertureOrigin;
}

export interface StudioDataset {
  id: number;
  file: File;
  product: SearchProduct | null;
  observation: FitsObservation | null;
  historyId?: string;
  layers?: readonly LightCurveLayer[];
  nextLayerId?: number;
  apertures?: readonly SavedAperture[];
  nextApertureId?: number;
  hiddenLayers: ReadonlySet<string>;
  outlierLayers?: ReadonlySet<string>;
  analysis?: PeriodAnalysisSettings;
}

export interface ApertureBuilderState {
  editingAperture: SavedAperture | null;
  previousCadence: number | null;
}

export interface LayerDialogState {
  open: boolean;
  initialConfig?: ActiveLayerConfig | null;
  initialName?: string;
  initialAperture?: SavedAperture | null;
}

export interface StudioState {
  datasets: readonly StudioDataset[];
  activeId: number | null;
  cadenceIndex: number | null;
  isPlaying: boolean;
  playbackFps: number;
  selectedPixels: PixelSelection;
  aperturePreview: readonly number[] | null;
  previewConfig: ActiveLayerConfig | null;
  apertureBuilder: ApertureBuilderState | null;
  layerDialog: LayerDialogState;
}

export interface StudioActions {
  configureAnalysis: (changes: Partial<PeriodAnalysisSettings>) => void;
  addDataset: (
    file: File,
    product: SearchProduct | null,
    signal: AbortSignal,
    historyId?: string,
  ) => Promise<void>;
  activateDataset: (id: number | null) => void;
  removeDataset: (id: number) => void;
  selectCadence: (index: number | null) => void;
  togglePlayback: () => void;
  setPlaybackFps: (fps: number) => void;
  selectPixels: (indices: readonly number[], mode: PixelSelectionMode) => void;
  clearPixelSelection: () => void;
  removePixel: (index: number) => void;
  setAperturePreview: (indices: readonly number[] | null) => void;
  openApertureBuilder: (editingAperture?: SavedAperture | null) => void;
  cancelApertureBuilder: () => void;
  saveAperture: (draft: ApertureDraft, options?: { createLayer?: boolean }) => void;
  removeAperture: (id: number) => void;
  openCreateLayer: () => void;
  openDuplicateLayer: (layer: LightCurveLayer) => void;
  openCreateLayerFromAperture: (aperture: SavedAperture) => void;
  openCreateLayerFromSelection: () => void;
  setLayerDialogOpen: (open: boolean) => void;
  createLayer: (name: string, config: ActiveLayerConfig, apertureLabel?: string) => void;
  renameLayer: (id: number, name: string) => void;
  removeLayer: (id: number) => void;
  toggleOutliers: (id: string) => void;
  toggleLayer: (id: string) => void;
  isolateLayer: (id: number) => void;
}

export interface StudioStoreOptions {
  loadObservation?: (file: File, signal: AbortSignal) => Promise<FitsObservation | null>;
  createExtractionStore?: (observation: FitsObservation) => LayerExtractionStore;
}

export function datasetTitle({ file, product, observation }: StudioDataset) {
  return product?.target_name ?? observation?.target ?? file.name;
}

export function selectActiveDataset(state: StudioState): StudioDataset | undefined {
  return state.datasets.find(({ id }) => id === state.activeId);
}

const initialState: StudioState = {
  datasets: [],
  activeId: null,
  cadenceIndex: null,
  isPlaying: false,
  playbackFps: 8,
  selectedPixels: emptyPixelSelection,
  aperturePreview: null,
  previewConfig: null,
  apertureBuilder: null,
  layerDialog: { open: false },
};

function resetTransientState(state: StudioState, activeId: number | null): StudioState {
  if (activeId === state.activeId) {
    return state.layerDialog.open ? { ...state, layerDialog: { open: false } } : state;
  }
  return {
    ...state,
    activeId,
    cadenceIndex: null,
    isPlaying: false,
    selectedPixels: emptyPixelSelection,
    aperturePreview: null,
    previewConfig: null,
    apertureBuilder: null,
    layerDialog: { open: false },
  };
}

export class StudioStore {
  private state: StudioState = initialState;
  private listeners = new Set<() => void>();
  private analysisStores = new Map<number, PeriodAnalysisStore>();
  private extractionStores = new Map<number, LayerExtractionStore>();
  private playbackTimer: ReturnType<typeof setInterval> | null = null;
  private previewTimer: ReturnType<typeof setTimeout> | null = null;
  private nextId = 0;
  private loadObservation: (file: File, signal: AbortSignal) => Promise<FitsObservation | null>;
  private createExtractionStore: (observation: FitsObservation) => LayerExtractionStore;

  readonly actions: StudioActions;

  constructor(options?: StudioStoreOptions) {
    this.loadObservation = options?.loadObservation ?? loadFits;
    this.createExtractionStore =
      options?.createExtractionStore ?? ((observation) => new LayerExtractionStore(observation));

    this.actions = {
      configureAnalysis: this.configureAnalysis,
      addDataset: this.addDataset,
      activateDataset: this.activateDataset,
      removeDataset: this.removeDataset,
      selectCadence: this.selectCadence,
      togglePlayback: this.togglePlayback,
      setPlaybackFps: this.setPlaybackFps,
      selectPixels: this.selectPixels,
      clearPixelSelection: this.clearPixelSelection,
      removePixel: this.removePixel,
      setAperturePreview: this.setAperturePreview,
      openApertureBuilder: this.openApertureBuilder,
      cancelApertureBuilder: this.cancelApertureBuilder,
      saveAperture: this.saveAperture,
      removeAperture: this.removeAperture,
      openCreateLayer: this.openCreateLayer,
      openDuplicateLayer: this.openDuplicateLayer,
      openCreateLayerFromAperture: this.openCreateLayerFromAperture,
      openCreateLayerFromSelection: this.openCreateLayerFromSelection,
      setLayerDialogOpen: this.setLayerDialogOpen,
      createLayer: this.createLayer,
      renameLayer: this.renameLayer,
      removeLayer: this.removeLayer,
      toggleOutliers: this.toggleOutliers,
      toggleLayer: this.toggleLayer,
      isolateLayer: this.isolateLayer,
    };
  }

  getSnapshot = (): StudioState => this.state;

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  /** Returns the persistent per-dataset LayerExtractionStore for an open dataset. */
  getExtractionStore(datasetId: number | null): LayerExtractionStore | null {
    if (datasetId === null) return null;
    return this.extractionStores.get(datasetId) ?? null;
  }

  getAnalysisStore(datasetId: number | null): PeriodAnalysisStore | null {
    if (datasetId === null) return null;
    let store = this.analysisStores.get(datasetId);
    if (!store) {
      store = new PeriodAnalysisStore();
      this.analysisStores.set(datasetId, store);
    }
    return store;
  }

  private ensureExtractionStore(dataset: StudioDataset): LayerExtractionStore | null {
    if (!dataset.observation) return null;
    const existing = this.extractionStores.get(dataset.id);
    if (existing) return existing;
    const created = this.createExtractionStore(dataset.observation);
    this.extractionStores.set(dataset.id, created);
    return created;
  }

  dispose() {
    for (const store of this.analysisStores.values()) store.close();
    this.clearPlaybackTimer();
    this.clearPreviewTimer();
    for (const store of this.extractionStores.values()) {
      store.close();
    }
  }

  private setState(next: StudioState) {
    if (next === this.state) return;
    this.state = next;
    for (const listener of this.listeners) listener();
  }

  private activeDataset(): StudioDataset | undefined {
    return selectActiveDataset(this.state);
  }

  private activeFrameCount(): number {
    return this.activeDataset()?.observation?.pixelFrames?.cadenceRows.length ?? 0;
  }

  private clearPlaybackTimer() {
    if (this.playbackTimer !== null) {
      clearInterval(this.playbackTimer);
      this.playbackTimer = null;
    }
  }

  private clearPreviewTimer() {
    if (this.previewTimer !== null) {
      clearTimeout(this.previewTimer);
      this.previewTimer = null;
    }
  }

  private syncPlaybackTimer() {
    this.clearPlaybackTimer();
    const { isPlaying, playbackFps, activeId } = this.state;
    const frameCount = this.activeFrameCount();
    if (!isPlaying || frameCount < 2 || activeId === null) return;
    this.playbackTimer = setInterval(() => {
      const current = this.state;
      const currentFrameCount = this.activeFrameCount();
      if (!current.isPlaying || current.activeId !== activeId || currentFrameCount < 2) {
        this.clearPlaybackTimer();
        return;
      }
      const nextFrame = ((current.cadenceIndex ?? -1) + 1) % currentFrameCount;
      this.setState({ ...current, cadenceIndex: nextFrame });
    }, 1000 / playbackFps);
  }

  private syncActiveExtractions() {
    this.clearPreviewTimer();
    const dataset = this.activeDataset();
    if (!dataset?.observation) return;
    const extractionStore = this.ensureExtractionStore(dataset);
    if (!extractionStore) return;
    const configs: ActiveLayerConfig[] = (dataset.layers ?? emptyLayers).map(
      (layer) => layer.config,
    );
    const { previewConfig } = this.state;
    if (!previewConfig) {
      extractionStore.request(configs);
      return;
    }
    configs.unshift(previewConfig);
    const delayMs = previewConfig.method === "sap" ? 60 : 120;
    this.previewTimer = setTimeout(() => {
      this.previewTimer = null;
      extractionStore.request(configs);
    }, delayMs);
  }

  private updateActiveDataset(update: (dataset: StudioDataset) => StudioDataset) {
    const { activeId } = this.state;
    if (activeId === null) return;
    this.setState({
      ...this.state,
      datasets: this.state.datasets.map((item) => (item.id === activeId ? update(item) : item)),
    });
  }

  private addDataset = async (
    file: File,
    product: SearchProduct | null,
    signal: AbortSignal,
    historyId?: string,
  ) => {
    const observation = await this.loadObservation(file, signal);
    signal.throwIfAborted();
    const current = this.state;
    const existing = historyId && current.datasets.find((item) => item.historyId === historyId);
    if (existing) {
      this.setState(resetTransientState(current, existing.id));
      this.syncPlaybackTimer();
      this.syncActiveExtractions();
      return;
    }
    const id = this.nextId++;
    const nextDataset: StudioDataset = {
      id,
      file,
      product,
      observation,
      historyId,
      hiddenLayers: initialHiddenLayers(observation?.series ?? []),
    };
    this.ensureExtractionStore(nextDataset);
    this.setState({
      ...current,
      datasets: [...current.datasets, nextDataset],
      activeId: id,
      cadenceIndex: null,
      isPlaying: false,
      selectedPixels: emptyPixelSelection,
      aperturePreview: null,
      previewConfig: null,
      apertureBuilder: null,
      layerDialog: { open: false },
    });
    this.syncPlaybackTimer();
    this.syncActiveExtractions();
  };

  private activateDataset = (id: number | null) => {
    this.setState(resetTransientState(this.state, id));
    this.syncPlaybackTimer();
    this.syncActiveExtractions();
  };

  private removeDataset = (id: number) => {
    this.analysisStores.get(id)?.close();
    this.analysisStores.delete(id);
    const extractionStore = this.extractionStores.get(id);
    if (extractionStore) {
      extractionStore.close();
      this.extractionStores.delete(id);
    }
    const current = this.state;
    const remaining = current.datasets.filter((item) => item.id !== id);
    const remainingActiveId =
      current.activeId === id ? (remaining.at(-1)?.id ?? null) : current.activeId;
    const nextBase = resetTransientState(current, remainingActiveId);
    this.setState({ ...nextBase, datasets: remaining });
    this.syncPlaybackTimer();
    this.syncActiveExtractions();
  };

  private selectCadence = (index: number | null) => {
    const current = this.state;
    if (current.cadenceIndex === index && !current.isPlaying) return;
    this.setState({ ...current, cadenceIndex: index, isPlaying: false });
    this.syncPlaybackTimer();
  };

  private togglePlayback = () => {
    if (this.activeFrameCount() < 2) return;
    const current = this.state;
    this.setState({
      ...current,
      cadenceIndex: current.cadenceIndex ?? 0,
      isPlaying: !current.isPlaying,
    });
    this.syncPlaybackTimer();
  };

  private setPlaybackFps = (fps: number) => {
    if (fps === this.state.playbackFps) return;
    this.setState({ ...this.state, playbackFps: fps });
    this.syncPlaybackTimer();
  };

  private selectPixels = (indices: readonly number[], mode: PixelSelectionMode) => {
    const current = this.state;
    const { activeId } = current;
    if (activeId === null) return;
    const nextSelection = selectPixels(current.selectedPixels, indices, mode);
    const added = [...nextSelection.keys()].filter((index) => !current.selectedPixels.has(index));
    this.setState({
      ...current,
      selectedPixels: nextSelection,
      datasets: added.length
        ? current.datasets.map((item) => {
            if (item.id !== activeId) return item;
            const hiddenLayers = new Set(item.hiddenLayers);
            for (const index of added) hiddenLayers.delete(`pixel:${index}`);
            return { ...item, hiddenLayers };
          })
        : current.datasets,
    });
  };

  private clearPixelSelection = () => {
    if (this.state.selectedPixels.size === 0) return;
    this.setState({ ...this.state, selectedPixels: emptyPixelSelection });
  };

  private removePixel = (index: number) => {
    this.selectPixels([index], "toggle");
  };

  private setAperturePreview = (indices: readonly number[] | null) => {
    const current = this.state;
    if (current.activeId === null) return;
    const nextPreview = indices ? [...indices] : null;
    const nextConfig = nextPreview?.length ? sapPreviewConfig(nextPreview) : null;
    this.setState({
      ...current,
      aperturePreview: nextPreview,
      previewConfig: nextConfig,
    });
    this.syncActiveExtractions();
  };

  private openApertureBuilder = (editingAperture: SavedAperture | null = null) => {
    const dataset = this.activeDataset();
    const frames = dataset?.observation?.pixelFrames;
    if (!frames) return;
    const initialPixels = editingAperture
      ? [...editingAperture.pixels]
      : evaluateThresholdMask(
          frames.median,
          frames.width,
          frames.height,
          3,
          "center",
          frames.values instanceof Float32Array,
        ).indices;
    const current = this.state;
    this.setState({
      ...current,
      cadenceIndex: null,
      isPlaying: false,
      aperturePreview: initialPixels,
      previewConfig: initialPixels.length ? sapPreviewConfig(initialPixels) : null,
      apertureBuilder: {
        editingAperture,
        previousCadence: current.apertureBuilder
          ? current.apertureBuilder.previousCadence
          : current.cadenceIndex,
      },
    });
    this.syncPlaybackTimer();
    this.syncActiveExtractions();
  };

  private cancelApertureBuilder = () => {
    const current = this.state;
    if (current.activeId === null) return;
    this.setState({
      ...current,
      cadenceIndex: current.apertureBuilder?.previousCadence ?? current.cadenceIndex,
      isPlaying: false,
      aperturePreview: null,
      previewConfig: null,
      apertureBuilder: null,
    });
    this.syncPlaybackTimer();
    this.syncActiveExtractions();
  };

  private saveAperture = (draft: ApertureDraft, options?: { createLayer?: boolean }) => {
    const pixels = canonicalPixels(draft.pixels);
    const dataset = this.activeDataset();
    if (!pixels.length || !dataset) return;
    const existingApertures = dataset.apertures ?? emptyApertures;
    const existing =
      draft.id != null ? existingApertures.find((item) => item.id === draft.id) : undefined;
    const nextApertureId = dataset.nextApertureId ?? 1;
    const id = existing ? existing.id : nextApertureId;
    const savedAperture: SavedAperture = {
      id,
      name: draft.name.trim() || `Aperture ${id}`,
      pixels,
      origin: draft.origin,
    };
    const current = this.state;
    const { activeId } = current;
    this.setState({
      ...current,
      datasets: current.datasets.map((item) => {
        if (item.id !== activeId) return item;
        const list = item.apertures ?? [];
        const hasExisting = draft.id != null && list.some((ap) => ap.id === draft.id);
        return {
          ...item,
          apertures: hasExisting
            ? list.map((ap) => (ap.id === savedAperture.id ? savedAperture : ap))
            : [...list, savedAperture],
          nextApertureId: hasExisting
            ? item.nextApertureId
            : Math.max(item.nextApertureId ?? 1, savedAperture.id + 1),
        };
      }),
      cadenceIndex: current.apertureBuilder?.previousCadence ?? current.cadenceIndex,
      isPlaying: false,
      aperturePreview: null,
      previewConfig: null,
      apertureBuilder: null,
      layerDialog: options?.createLayer
        ? { open: true, initialAperture: savedAperture }
        : current.layerDialog,
    });
    this.syncPlaybackTimer();
    this.syncActiveExtractions();
  };

  private removeAperture = (id: number) => {
    this.updateActiveDataset((item) => ({
      ...item,
      apertures: item.apertures?.filter((aperture) => aperture.id !== id),
    }));
  };

  private openCreateLayer = () => {
    this.setState({ ...this.state, layerDialog: { open: true } });
  };

  private openDuplicateLayer = (layer: LightCurveLayer) => {
    this.setState({
      ...this.state,
      layerDialog: {
        open: true,
        initialConfig: layer.config,
        initialName: `${layer.name} Copy`,
      },
    });
  };

  private openCreateLayerFromAperture = (aperture: SavedAperture) => {
    this.setState({
      ...this.state,
      layerDialog: { open: true, initialAperture: aperture },
    });
  };

  private openCreateLayerFromSelection = () => {
    this.setState({ ...this.state, layerDialog: { open: true } });
  };

  private setLayerDialogOpen = (open: boolean) => {
    this.setState({
      ...this.state,
      layerDialog: open ? { ...this.state.layerDialog, open: true } : { open: false },
    });
  };

  private createLayer = (name: string, config: ActiveLayerConfig, apertureLabel?: string) => {
    const trimmed = name.trim();
    const trimmedApertureLabel = apertureLabel?.trim() || undefined;
    const pixels =
      config.method !== "sff" || config.inputSource === "tpf"
        ? config.apertureMask === "custom" && config.customPixels?.length
          ? [...config.customPixels]
          : undefined
        : undefined;
    this.updateActiveDataset((item) => {
      const nextLayerId = item.nextLayerId ?? 1;
      return {
        ...item,
        layers: [
          ...(item.layers ?? []),
          {
            id: nextLayerId,
            name: trimmed || `${config.method.toUpperCase()} ${nextLayerId}`,
            config,
            pixels,
            apertureLabel: trimmedApertureLabel,
          },
        ],
        nextLayerId: nextLayerId + 1,
      };
    });
    this.syncActiveExtractions();
  };

  private renameLayer = (id: number, name: string) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    this.updateActiveDataset((item) => ({
      ...item,
      layers: item.layers?.map((layer) => (layer.id === id ? { ...layer, name: trimmed } : layer)),
    }));
  };

  private removeLayer = (id: number) => {
    this.updateActiveDataset((item) => ({
      ...item,
      layers: item.layers?.filter((layer) => layer.id !== id),
      hiddenLayers: new Set([...item.hiddenLayers].filter((layer) => layer !== `aperture:${id}`)),
      outlierLayers: new Set(
        [...(item.outlierLayers ?? [])].filter((layer) => layer !== `aperture:${id}`),
      ),
    }));
    this.syncActiveExtractions();
  };

  private configureAnalysis = (changes: Partial<PeriodAnalysisSettings>) => {
    this.updateActiveDataset((item) => {
      const previous = item.analysis ?? defaultPeriodAnalysis;
      const invalidate =
        (changes.search !== undefined && changes.search !== previous.search) ||
        (changes.hideFlagged !== undefined && changes.hideFlagged !== previous.hideFlagged);
      return {
        ...item,
        analysis: {
          ...previous,
          ...changes,
          selectedIndex: invalidate
            ? null
            : changes.selectedIndex === undefined
              ? previous.selectedIndex
              : changes.selectedIndex,
        },
      };
    });
  };

  private toggleOutliers = (id: string) => {
    this.updateActiveDataset((item) => {
      const outlierLayers = new Set(item.outlierLayers);
      if (!outlierLayers.delete(id)) outlierLayers.add(id);
      return { ...item, outlierLayers };
    });
  };

  private toggleLayer = (id: string) => {
    this.updateActiveDataset((item) => {
      const hiddenLayers = new Set(item.hiddenLayers);
      if (!hiddenLayers.delete(id)) hiddenLayers.add(id);
      return { ...item, hiddenLayers };
    });
  };

  private isolateLayer = (id: number) => {
    const { selectedPixels } = this.state;
    this.updateActiveDataset((item) => {
      const all = visibleLayerIds(
        item.observation?.series ?? [],
        item.layers ?? emptyLayers,
        selectedPixels,
        new Set(),
      );
      return {
        ...item,
        hiddenLayers: new Set(all.filter((layer) => layer !== `aperture:${id}`)),
      };
    });
  };
}
