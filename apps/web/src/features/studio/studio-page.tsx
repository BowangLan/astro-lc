import { ArrowUpRight, Download, FileUp, Orbit, X } from "lucide-react";
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { Button } from "@/components/ui/button";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Spinner } from "@/components/ui/spinner";
import { saveFitsFile } from "@/features/archive-search/api";
import type { LoadArchiveProduct, SearchProduct } from "@/features/archive-search/api";
import { ArchiveSearch } from "@/features/archive-search/archive-search";
import { DownloadHistory } from "@/features/archive-search/download-history";
import type { FitsObservation } from "./fits";
import { FitsInspector } from "./fits-inspector";
import { loadFits } from "./load-fits";
import { pldPreviewConfig, summarizeLayerConfig } from "./light-curve-layer";
import type { ActiveLayerConfig, LightCurveLayer } from "./light-curve-layer";
import { initialHiddenLayers, visibleLayerIds } from "./layer-visibility";
import { useActiveLayer } from "./use-active-layer";
import { emptyPixelSelection, selectPixels } from "./pixel-selection";
import type { PixelSelection, PixelSelectionMode } from "./pixel-selection";
import { PixelWindow } from "./pixel-window";
import { StudioWindow } from "./studio-window";

const FluxCharts = lazy(() =>
  import("./flux-charts").then((module) => ({ default: module.FluxCharts })),
);
const emptyLayers: readonly LightCurveLayer[] = [];
const wideWorkspace = "(min-width: 48rem)";
const panelClass = "flex min-h-0 min-w-0 flex-col [&>section]:flex-1";
// Keep vertical page scrolling available over the chart on short touch screens.
const chartPanelClass = `${panelClass} touch-pan-y!`;
const panelStyle = { overflow: "hidden" } as const;
const handleClass =
  "w-3 bg-transparent aria-[orientation=horizontal]:h-3 [&>div]:bg-muted-foreground/40 hover:[&>div]:bg-muted-foreground focus-visible:[&>div]:bg-foreground";

function subscribeToWorkspaceWidth(onChange: () => void) {
  const media = window.matchMedia(wideWorkspace);
  media.addEventListener("change", onChange);
  return () => media.removeEventListener("change", onChange);
}

function isWideWorkspace() {
  return window.matchMedia(wideWorkspace).matches;
}

interface Dataset {
  id: number;
  file: File;
  product: SearchProduct | null;
  observation: FitsObservation | null;
  historyId?: string;
  layers?: readonly LightCurveLayer[];
  nextLayerId?: number;
  hiddenLayers: ReadonlySet<string>;
  outlierLayers?: ReadonlySet<string>;
}

interface Workspace {
  datasets: Dataset[];
  activeId: number | null;
  cadenceIndex: number | null;
  isPlaying: boolean;
  selectedPixels: PixelSelection;
  aperturePreview: readonly number[] | null;
}

export function StudioPage() {
  const [workspace, setWorkspace] = useState<Workspace>({
    datasets: [],
    activeId: null,
    cadenceIndex: null,
    isPlaying: false,
    selectedPixels: emptyPixelSelection,
    aperturePreview: null,
  });
  const [localImport, setLocalImport] = useState<{ pending: boolean; error?: string }>({
    pending: false,
  });
  const [playbackFps, setPlaybackFps] = useState(8);

  const importController = useRef<AbortController | null>(null);
  const nextId = useRef(0);
  const { datasets, activeId, cadenceIndex, isPlaying, selectedPixels, aperturePreview } =
    workspace;
  const dataset = datasets.find(({ id }) => id === activeId);
  const frameCount = dataset?.observation?.pixelFrames?.cadenceRows.length ?? 0;
  const { layer: activeLayer, count: visibleLayerCount } = useActiveLayer(
    dataset?.observation,
    dataset?.layers ?? emptyLayers,
    selectedPixels,
    dataset?.hiddenLayers,
  );
  const focusedAperture = activeLayer?.aperture ?? null;
  const wide = useSyncExternalStore(subscribeToWorkspaceWidth, isWideWorkspace);

  useEffect(() => () => importController.current?.abort(), []);

  useEffect(() => {
    if (!isPlaying || frameCount < 2) return;
    const timer = window.setInterval(() => {
      setWorkspace((previous) => {
        if (!previous.isPlaying || previous.activeId !== activeId) return previous;
        const nextFrame = ((previous.cadenceIndex ?? -1) + 1) % frameCount;
        return { ...previous, cadenceIndex: nextFrame };
      });
    }, 1000 / playbackFps);
    return () => window.clearInterval(timer);
  }, [activeId, frameCount, isPlaying, playbackFps]);

  function selectCadence(index: number | null) {
    setWorkspace((previous) =>
      previous.cadenceIndex === index && !previous.isPlaying
        ? previous
        : { ...previous, cadenceIndex: index, isPlaying: false },
    );
  }

  function togglePlayback() {
    if (frameCount < 2) return;
    setWorkspace((previous) => ({
      ...previous,
      cadenceIndex: previous.cadenceIndex ?? 0,
      isPlaying: !previous.isPlaying,
    }));
  }

  const onSelectPixels = useCallback(
    (indices: readonly number[], mode: PixelSelectionMode) => {
      setWorkspace((previous) => {
        if (previous.activeId !== activeId) return previous;
        const selectedPixels = selectPixels(previous.selectedPixels, indices, mode);
        const added = [...selectedPixels.keys()].filter(
          (index) => !previous.selectedPixels.has(index),
        );
        return {
          ...previous,
          selectedPixels,
          datasets: added.length
            ? previous.datasets.map((item) => {
                if (item.id !== activeId) return item;
                const hiddenLayers = new Set(item.hiddenLayers);
                for (const index of added) hiddenLayers.delete(`pixel:${index}`);
                return { ...item, hiddenLayers };
              })
            : previous.datasets,
        };
      });
    },
    [activeId],
  );

  const clearPixelSelection = useCallback(() => {
    setWorkspace((previous) => ({ ...previous, selectedPixels: emptyPixelSelection }));
  }, []);

  function previewAperture(indices: readonly number[] | null) {
    setWorkspace((previous) =>
      previous.activeId === activeId
        ? { ...previous, aperturePreview: indices ? [...indices] : null }
        : previous,
    );
  }

  function applyAperture(indices: readonly number[]) {
    if (!indices.length) return;
    const pixels = [...indices];
    setWorkspace((previous) =>
      previous.activeId === activeId
        ? {
            ...previous,
            datasets: previous.datasets.map((item) => {
              if (item.id !== activeId) return item;
              const nextLayerId = item.nextLayerId ?? 1;
              return {
                ...item,
                layers: [
                  ...(item.layers ?? []),
                  {
                    id: nextLayerId,
                    name: `Aperture ${nextLayerId}`,
                    config: pldPreviewConfig(pixels),
                    pixels,
                  },
                ],
                nextLayerId: nextLayerId + 1,
              };
            }),
            aperturePreview: null,
            selectedPixels: emptyPixelSelection,
          }
        : previous,
    );
  }

  const updateLayers = useCallback(
    (update: (dataset: Dataset) => Dataset) => {
      setWorkspace((previous) =>
        previous.activeId === activeId
          ? {
              ...previous,
              datasets: previous.datasets.map((item) =>
                item.id === activeId ? update(item) : item,
              ),
            }
          : previous,
      );
    },
    [activeId],
  );

  const createLayer = useCallback(
    (name: string, config: ActiveLayerConfig) => {
      const trimmed = name.trim();
      const pixels =
        config.method !== "sff" || config.inputSource === "tpf"
          ? config.apertureMask === "custom" && config.customPixels?.length
            ? [...config.customPixels]
            : undefined
          : undefined;
      updateLayers((item) => {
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
            },
          ],
          nextLayerId: nextLayerId + 1,
        };
      });
    },
    [updateLayers],
  );

  const renameLayer = useCallback(
    (id: number, name: string) => {
      const trimmed = name.trim();
      if (!trimmed) return;
      updateLayers((item) => ({
        ...item,
        layers: item.layers?.map((layer) =>
          layer.id === id ? { ...layer, name: trimmed } : layer,
        ),
      }));
    },
    [updateLayers],
  );

  const removeLayer = useCallback(
    (id: number) => {
      updateLayers((item) => ({
        ...item,
        layers: item.layers?.filter((layer) => layer.id !== id),
        hiddenLayers: new Set([...item.hiddenLayers].filter((layer) => layer !== `aperture:${id}`)),
        outlierLayers: new Set(
          [...(item.outlierLayers ?? [])].filter((layer) => layer !== `aperture:${id}`),
        ),
      }));
    },
    [updateLayers],
  );

  const toggleOutliers = useCallback(
    (id: string) => {
      updateLayers((item) => {
        const outlierLayers = new Set(item.outlierLayers);
        if (!outlierLayers.delete(id)) outlierLayers.add(id);
        return { ...item, outlierLayers };
      });
    },
    [updateLayers],
  );

  const toggleLayer = useCallback(
    (id: string) => {
      updateLayers((item) => {
        const hiddenLayers = new Set(item.hiddenLayers);
        if (!hiddenLayers.delete(id)) hiddenLayers.add(id);
        return { ...item, hiddenLayers };
      });
    },
    [updateLayers],
  );

  const isolateLayer = useCallback(
    (id: number) => {
      updateLayers((item) => {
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
    },
    [updateLayers, selectedPixels],
  );
  const removePixel = useCallback(
    (index: number) => onSelectPixels([index], "toggle"),
    [onSelectPixels],
  );

  async function addDataset(
    file: File,
    product: SearchProduct | null,
    signal: AbortSignal,
    historyId?: string,
  ) {
    const observation = await loadFits(file, signal);
    signal.throwIfAborted();
    const id = nextId.current++;
    setWorkspace((previous) => {
      const existing = historyId && previous.datasets.find((item) => item.historyId === historyId);
      return existing
        ? activateDataset(previous, existing.id)
        : {
            datasets: [
              ...previous.datasets,
              {
                id,
                file,
                product,
                observation,
                historyId,
                hiddenLayers: initialHiddenLayers(observation?.series ?? []),
              },
            ],
            activeId: id,
            cadenceIndex: null,
            isPlaying: false,
            selectedPixels: emptyPixelSelection,
            aperturePreview: null,
          };
    });
  }

  async function importFile(file: File) {
    importController.current?.abort();
    const controller = new AbortController();
    importController.current = controller;
    setLocalImport({ pending: true });
    try {
      await addDataset(file, null, controller.signal);
      setLocalImport({ pending: false });
    } catch (error) {
      if (controller.signal.aborted) return;
      setLocalImport({
        pending: false,
        error: error instanceof Error ? error.message : "Could not load this file.",
      });
    }
  }

  function removeDataset(id: number) {
    setWorkspace((previous) => {
      const remaining = previous.datasets.filter((item) => item.id !== id);
      const remainingActiveId =
        previous.activeId === id ? (remaining.at(-1)?.id ?? null) : previous.activeId;
      return { ...activateDataset(previous, remainingActiveId), datasets: remaining };
    });
  }

  return (
    <main className="studio-page flex min-w-0 flex-col">
      <h1 className="sr-only">Light Curve Studio</h1>
      <StudioToolbar
        dataset={dataset}
        importing={localImport.pending}
        onImport={importFile}
        onLoad={addDataset}
      />
      {localImport.error ? (
        <p role="alert" className="border-b px-3 py-2 text-xs wrap-anywhere text-destructive">
          {localImport.error}
        </p>
      ) : null}
      <div className="min-h-0 min-w-0 flex-1 p-3">
        <ResizablePanelGroup
          orientation={wide ? "horizontal" : "vertical"}
          className="touch-pan-y!"
        >
          <ResizablePanel
            id="studio-chart"
            minSize={wide ? "24rem" : "27rem"}
            className={chartPanelClass}
            style={panelStyle}
          >
            <ResizablePanelGroup orientation="vertical" className="touch-pan-y!">
              <ResizablePanel
                id="light-curve"
                minSize={wide ? "14rem" : "16rem"}
                className={chartPanelClass}
                style={panelStyle}
              >
                <MainContent
                  dataset={dataset}
                  cadenceIndex={cadenceIndex}
                  onSelectCadence={selectCadence}
                  selectedPixels={selectedPixels}
                  onClearPixels={clearPixelSelection}
                  aperturePreview={aperturePreview}
                  onCreateLayer={createLayer}
                  onRenameLayer={renameLayer}
                  onRemoveLayer={removeLayer}
                  onToggleOutliers={toggleOutliers}
                  onToggleLayer={toggleLayer}
                  onIsolateLayer={isolateLayer}
                  onRemovePixel={removePixel}
                />
              </ResizablePanel>
              <ResizableHandle
                withHandle
                aria-label="Resize light curve and pixel workspace"
                className={handleClass}
              />
              <ResizablePanel
                id="pixel-workspace"
                defaultSize={wide ? "40vh" : "12.25rem"}
                minSize="10rem"
                className={panelClass}
                style={panelStyle}
              >
                <ResizablePanelGroup orientation="horizontal">
                  <ResizablePanel
                    id="pixels"
                    defaultSize={wide ? "36vh" : "11rem"}
                    minSize="7rem"
                    className={panelClass}
                    style={panelStyle}
                  >
                    <PixelWindow
                      key={dataset?.id}
                      observation={dataset?.observation}
                      cadenceIndex={cadenceIndex}
                      hasDataset={Boolean(dataset)}
                      isPlaying={isPlaying}
                      playbackFps={playbackFps}
                      onTogglePlayback={togglePlayback}
                      onChangePlaybackFps={setPlaybackFps}
                      onShowMedian={() => selectCadence(null)}
                      onRestoreCadence={selectCadence}
                      selectedPixels={selectedPixels}
                      onSelectPixels={onSelectPixels}
                      activeLayer={activeLayer}
                      focusedAperture={focusedAperture}
                      visibleLayerCount={visibleLayerCount}
                      previewPixels={aperturePreview}
                      onPreviewPixelsChange={previewAperture}
                      onApplyAperture={applyAperture}
                    />
                  </ResizablePanel>
                  <ResizableHandle
                    withHandle
                    aria-label="Resize pixels and operations"
                    className={handleClass}
                  />
                  <ResizablePanel
                    id="operations"
                    minSize="6rem"
                    className={panelClass}
                    style={panelStyle}
                  >
                    <StudioWindow label="Operations">
                      {dataset?.layers?.map((layer) => (
                        <p key={layer.id} className="px-3 py-1 text-xs">
                          {layer.name} · {summarizeLayerConfig(layer.config, layer.pixels?.length)}
                        </p>
                      ))}
                    </StudioWindow>
                  </ResizablePanel>
                </ResizablePanelGroup>
              </ResizablePanel>
            </ResizablePanelGroup>
          </ResizablePanel>
          <ResizableHandle
            withHandle
            aria-label="Resize chart and sidebar"
            className={handleClass}
          />
          <ResizablePanel
            id="studio-sidebar"
            defaultSize={wide ? "24%" : "31%"}
            minSize={wide ? "14rem" : "15rem"}
            maxSize={wide ? "50%" : undefined}
            className={panelClass}
            style={panelStyle}
          >
            <aside aria-label="Studio sidebar" className="flex min-h-0 min-w-0 flex-1">
              <ResizablePanelGroup orientation="vertical">
                <ResizablePanel
                  id="studio-history"
                  defaultSize="55%"
                  minSize="4.5rem"
                  className={panelClass}
                  style={panelStyle}
                >
                  <DownloadHistory onLoad={addDataset} />
                </ResizablePanel>
                <ResizableHandle
                  withHandle
                  aria-label="Resize download history and datasets"
                  className={handleClass}
                />
                <ResizablePanel
                  id="studio-datasets"
                  defaultSize="30%"
                  minSize="4.5rem"
                  className={panelClass}
                  style={panelStyle}
                >
                  <DatasetWindow
                    datasets={datasets}
                    activeId={activeId}
                    onSelect={(id) => setWorkspace((previous) => activateDataset(previous, id))}
                    onRemove={removeDataset}
                  />
                </ResizablePanel>
                <ResizableHandle
                  withHandle
                  aria-label="Resize datasets and controls"
                  className={handleClass}
                />
                <ResizablePanel
                  id="studio-controls"
                  defaultSize="15%"
                  minSize="3.25rem"
                  className={panelClass}
                  style={panelStyle}
                >
                  <StudioWindow label="Controls" />
                </ResizablePanel>
              </ResizablePanelGroup>
            </aside>
          </ResizablePanel>
        </ResizablePanelGroup>
      </div>
    </main>
  );
}

function activateDataset(workspace: Workspace, id: number | null): Workspace {
  return id === workspace.activeId
    ? workspace
    : {
        ...workspace,
        activeId: id,
        cadenceIndex: null,
        isPlaying: false,
        selectedPixels: emptyPixelSelection,
        aperturePreview: null,
      };
}

function StudioToolbar({
  dataset,
  importing,
  onImport,
  onLoad,
}: {
  dataset?: Dataset;
  importing: boolean;
  onImport: (file: File) => Promise<void>;
  onLoad: LoadArchiveProduct;
}) {
  const fileInput = useRef<HTMLInputElement>(null);

  return (
    <header className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1.5 border-b px-3 py-2">
      <div className="mr-1 flex items-center gap-1.5 border-r pr-3 text-xs font-medium">
        <Orbit aria-hidden="true" className="size-4 text-muted-foreground" />
        <span className="hidden sm:inline">Astro LC</span>
      </div>
      <ArchiveSearch onLoad={onLoad} />
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={importing}
        onClick={() => fileInput.current?.click()}
      >
        {importing ? <Spinner aria-hidden="true" /> : <FileUp aria-hidden="true" />}
        {importing ? "Reading FITS…" : "Open FITS"}
      </Button>
      <input
        ref={fileInput}
        type="file"
        accept=".fits,.fit,.fts,.gz,.fz,application/fits,image/fits,application/gzip"
        className="hidden"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) void onImport(file);
        }}
      />
      <div className="ml-auto flex items-center justify-end gap-2 sm:min-w-0 sm:flex-1">
        {dataset ? (
          <>
            <span
              className="hidden truncate px-1 text-xs text-muted-foreground sm:inline"
              title={dataset.file.name}
            >
              {dataset.file.name}
            </span>
            <FitsInspector key={dataset.id} file={dataset.file} />
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => saveFitsFile(dataset.file)}
            >
              <Download aria-hidden="true" />
              <span className="sr-only sm:not-sr-only">Save FITS</span>
            </Button>
          </>
        ) : null}
        <Button asChild variant="ghost" size="sm">
          <a href="/docs" target="_blank" rel="noreferrer" title="API Reference">
            <span className="sr-only md:not-sr-only">API Reference</span>
            <ArrowUpRight aria-hidden="true" />
          </a>
        </Button>
      </div>
    </header>
  );
}

function MainContent({
  dataset,
  cadenceIndex,
  onSelectCadence,
  selectedPixels,
  onClearPixels,
  aperturePreview,
  onCreateLayer,
  onRenameLayer,
  onRemoveLayer,
  onToggleLayer,
  onToggleOutliers,
  onIsolateLayer,
  onRemovePixel,
}: {
  dataset?: Dataset;
  cadenceIndex: number | null;
  onSelectCadence: (index: number | null) => void;
  selectedPixels: PixelSelection;
  onClearPixels: () => void;
  aperturePreview: readonly number[] | null;
  onCreateLayer: (name: string, config: ActiveLayerConfig) => void;
  onRenameLayer: (id: number, name: string) => void;
  onRemoveLayer: (id: number) => void;
  onToggleLayer: (id: string) => void;
  onToggleOutliers: (id: string) => void;
  onIsolateLayer: (id: number) => void;
  onRemovePixel: (index: number) => void;
}) {
  return (
    <section
      aria-label={dataset ? `Chart for ${datasetTitle(dataset)}` : "Chart"}
      className="flex min-h-0 min-w-0 flex-col rounded-xl border bg-card"
    >
      {dataset?.observation ? (
        <Suspense
          fallback={
            <p
              role="status"
              className="flex min-h-0 flex-1 items-center justify-center gap-2 text-xs text-muted-foreground"
            >
              <Spinner aria-hidden="true" />
              Preparing charts…
            </p>
          }
        >
          <FluxCharts
            key={dataset.id}
            observation={dataset.observation}
            cadenceIndex={cadenceIndex}
            onSelectCadence={onSelectCadence}
            selectedPixels={selectedPixels}
            onClearPixels={onClearPixels}
            customLayers={dataset.layers ?? emptyLayers}
            nextLayerNumber={dataset.nextLayerId ?? 1}
            onCreateLayer={onCreateLayer}
            onRenameLayer={onRenameLayer}
            onRemoveLayer={onRemoveLayer}
            outlierLayers={dataset.outlierLayers}
            onToggleOutliers={onToggleOutliers}
            hidden={dataset.hiddenLayers}
            onToggleLayer={onToggleLayer}
            onIsolateLayer={onIsolateLayer}
            onRemovePixel={onRemovePixel}
            aperturePreview={aperturePreview}
          />
        </Suspense>
      ) : (
        <p className="grid flex-1 place-items-center px-3 text-center text-xs text-muted-foreground">
          {dataset
            ? "No light curve in this FITS file. Use Inspect FITS to view its data."
            : "No observation loaded"}
        </p>
      )}
    </section>
  );
}

function DatasetWindow({
  datasets,
  activeId,
  onSelect,
  onRemove,
}: {
  datasets: Dataset[];
  activeId: number | null;
  onSelect: (id: number) => void;
  onRemove: (id: number) => void;
}) {
  return (
    <StudioWindow label="Datasets" count={datasets.length}>
      {datasets.length ? (
        <ul className="min-h-0 divide-y overflow-y-auto">
          {datasets.map((item) => (
            <li key={item.id} className="flex items-center gap-1 px-2 py-1">
              <button
                type="button"
                aria-pressed={item.id === activeId}
                className="min-w-0 flex-1 cursor-pointer rounded-md px-2 py-1.5 text-left outline-ring hover:bg-muted focus-visible:outline-2 aria-pressed:bg-sidebar-accent aria-pressed:text-sidebar-accent-foreground"
                onClick={() => onSelect(item.id)}
                title={item.file.name}
              >
                <span className="block truncate text-sm font-medium">{datasetTitle(item)}</span>
                <span className="block truncate font-mono text-[0.6875rem] text-muted-foreground">
                  {item.file.name}
                </span>
              </button>
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                aria-label={`Remove ${item.file.name}`}
                onClick={() => onRemove(item.id)}
              >
                <X aria-hidden="true" />
              </Button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="px-3 py-2.5 text-xs text-muted-foreground">No open FITS files</p>
      )}
    </StudioWindow>
  );
}

function datasetTitle({ file, product, observation }: Dataset) {
  return product?.target_name ?? observation?.target ?? file.name;
}
