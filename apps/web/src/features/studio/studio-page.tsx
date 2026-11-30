import { useMemo, useSyncExternalStore } from "react";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { DownloadHistory } from "@/features/archive-search/download-history";
import { CreateLayerDialog } from "./create-layer-dialog";
import { DatasetWindow } from "./dataset-window";
import { OperationsWindow } from "./operations-window";
import { PixelWindow } from "./pixel-window";
import { StudioChartPanel } from "./studio-chart-panel";
import { StudioProvider } from "./studio-provider";
import type { FitsObservation } from "./fits";
import { emptyApertures } from "./studio-store";
import type { StudioDataset } from "./studio-store";
import { StudioToolbar } from "./studio-toolbar";
import { StudioWindow } from "./studio-window";
import { useActiveDataset, useStudioActions, useStudioSelector } from "./use-studio-store";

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

export function StudioPage() {
  return (
    <StudioProvider>
      <StudioWorkspaceLayout />
    </StudioProvider>
  );
}

function StudioWorkspaceLayout() {
  const wide = useSyncExternalStore(subscribeToWorkspaceWidth, isWideWorkspace);

  return (
    <main className="studio-page flex min-w-0 flex-col">
      <h1 className="sr-only">Light Curve Studio</h1>
      <StudioToolbar />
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
                <StudioChartPanel />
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
                    <PixelWindow />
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
                    <OperationsWindow />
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
                  <StudioDownloadHistory />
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
                  <DatasetWindow />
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
      <StudioCreateLayerDialog />
    </main>
  );
}

function StudioDownloadHistory() {
  const { addDataset } = useStudioActions();
  return <DownloadHistory onLoad={addDataset} />;
}

function StudioCreateLayerDialog() {
  const dataset = useActiveDataset();
  if (!dataset?.observation) return null;
  return <ConnectedCreateLayerDialog dataset={dataset} observation={dataset.observation} />;
}

function ConnectedCreateLayerDialog({
  dataset,
  observation,
}: {
  dataset: StudioDataset;
  observation: FitsObservation;
}) {
  const layerDialog = useStudioSelector((state) => state.layerDialog);
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const { setLayerDialogOpen, openApertureBuilder, createLayer } = useStudioActions();
  const selectedPixelList = useMemo(() => [...selectedPixels.keys()], [selectedPixels]);

  return (
    <CreateLayerDialog
      open={layerDialog.open}
      observation={observation}
      nextLayerNumber={dataset.nextLayerId ?? 1}
      savedApertures={dataset.apertures ?? emptyApertures}
      selectedPixels={selectedPixelList}
      initialConfig={layerDialog.initialConfig}
      initialName={layerDialog.initialName}
      initialAperture={layerDialog.initialAperture}
      onOpenChange={setLayerDialogOpen}
      onOpenApertureBuilder={() => openApertureBuilder(null)}
      onCreate={createLayer}
    />
  );
}
