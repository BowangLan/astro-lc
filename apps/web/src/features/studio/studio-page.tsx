import { lazy, Suspense, useMemo } from "react";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { DownloadHistory } from "@/features/archive-search/download-history";
import { useIsMobile } from "@/hooks/use-mobile";
import { CreateLayerDialog } from "./components/create-layer-dialog";
import { DatasetWindow } from "./components/dataset-window";
import { PeriodAnalysisWindows } from "./components/period-analysis-windows";
import { PixelWindow } from "./components/pixel-window";
import { StudioChartPanel } from "./components/studio-chart-panel";
import { StudioToolbar } from "./components/studio-toolbar";
import { StudioWindow } from "./components/studio-window";
import { useActiveDataset, useStudioActions, useStudioSelector } from "./hooks/use-studio-store";
import type { FitsObservation } from "./model/fits";
import { StudioProvider } from "./state/studio-provider";
import { emptyApertures } from "./state/studio-store";
import type { StudioDataset } from "./state/studio-store";

const panelClass = "flex min-h-0 min-w-0 flex-col [&>section]:flex-1";
// Keep vertical page scrolling available over the chart on short touch screens.
const chartPanelClass = `${panelClass} touch-pan-y!`;
const panelStyle = { overflow: "hidden" } as const;
const handleClass =
  "w-3 bg-transparent aria-[orientation=horizontal]:h-3 [&>div]:bg-muted-foreground/40 hover:[&>div]:bg-muted-foreground focus-visible:[&>div]:bg-foreground";

const DebugWorkspace = import.meta.env.DEV
  ? lazy(() => import("./components/studio-debug-workspace"))
  : null;

export function StudioPage() {
  if (DebugWorkspace && new URLSearchParams(location.search).has("debug")) {
    return (
      <Suspense fallback={<p>Loading data debugger…</p>}>
        <DebugWorkspace>
          <StudioWorkspaceLayout />
        </DebugWorkspace>
      </Suspense>
    );
  }
  return (
    <StudioProvider>
      <StudioWorkspaceLayout />
    </StudioProvider>
  );
}

function StudioWorkspaceLayout() {
  const wide = !useIsMobile();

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
            minSize={wide ? "26rem" : "27rem"}
            className={chartPanelClass}
            style={panelStyle}
          >
            <ResizablePanelGroup orientation="vertical" className="touch-pan-y!">
              <ResizablePanel
                id="flux-workspace"
                defaultSize="60%"
                minSize={wide ? "18rem" : "29rem"}
                className={chartPanelClass}
                style={panelStyle}
              >
                <ResizablePanelGroup
                  orientation={wide ? "horizontal" : "vertical"}
                  className="touch-pan-y!"
                >
                  <ResizablePanel
                    id="light-curve"
                    defaultSize={wide ? "70%" : "60%"}
                    minSize="16rem"
                    className={chartPanelClass}
                    style={panelStyle}
                  >
                    <StudioChartPanel />
                  </ResizablePanel>
                  <ResizableHandle
                    withHandle
                    aria-label="Resize light curve and pixels"
                    className={handleClass}
                  />
                  <ResizablePanel
                    id="pixels"
                    defaultSize={wide ? "30%" : "40%"}
                    minSize={wide ? "9rem" : "12rem"}
                    className={panelClass}
                    style={panelStyle}
                  >
                    <PixelWindow />
                  </ResizablePanel>
                </ResizablePanelGroup>
              </ResizablePanel>
              <ResizableHandle
                withHandle
                aria-label="Resize flux workspace and period analysis"
                className={handleClass}
              />
              <ResizablePanel
                id="period-analysis"
                defaultSize="40%"
                minSize={wide ? "24rem" : "48rem"}
                className={panelClass}
                style={panelStyle}
              >
                <PeriodAnalysisWindows />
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
