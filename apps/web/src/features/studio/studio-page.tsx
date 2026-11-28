import { Activity, Download, FileUp, Files, X } from "lucide-react";
import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { saveFitsFile } from "@/features/archive-search/api";
import type { SearchProduct } from "@/features/archive-search/api";
import { ArchiveSearch } from "@/features/archive-search/archive-search";
import { DownloadHistory } from "@/features/archive-search/download-history";
import type { FitsObservation } from "./fits";
import { loadFits } from "./load-fits";

const FluxCharts = lazy(() =>
  import("./flux-charts").then((module) => ({ default: module.FluxCharts })),
);

interface Dataset {
  id: number;
  file: File;
  product: SearchProduct | null;
  observation: FitsObservation;
  historyId?: string;
}

export function StudioPage() {
  const [workspace, setWorkspace] = useState<{ datasets: Dataset[]; activeId: number | null }>({
    datasets: [],
    activeId: null,
  });
  const [localImport, setLocalImport] = useState<{ pending: boolean; error?: string }>({
    pending: false,
  });
  const fileInput = useRef<HTMLInputElement>(null);
  const importController = useRef<AbortController | null>(null);
  const nextId = useRef(0);
  const { datasets, activeId } = workspace;
  const dataset = datasets.find(({ id }) => id === activeId);

  useEffect(() => () => importController.current?.abort(), []);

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
        ? { ...previous, activeId: existing.id }
        : {
            datasets: [...previous.datasets, { id, file, product, observation, historyId }],
            activeId: id,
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
      return {
        datasets: remaining,
        activeId: previous.activeId === id ? (remaining.at(-1)?.id ?? null) : previous.activeId,
      };
    });
  }

  return (
    <div className="min-w-0 space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b pb-5">
        <div className="space-y-1.5">
          <h1 className="text-3xl leading-none font-semibold tracking-[-0.045em] sm:text-4xl">
            Light Curve Studio
          </h1>
          <p className="text-sm text-muted-foreground">
            Search the archive and explore observations in your browser.
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="lg"
          disabled={localImport.pending}
          onClick={() => fileInput.current?.click()}
        >
          {localImport.pending ? <Spinner aria-hidden="true" /> : <FileUp aria-hidden="true" />}
          {localImport.pending ? "Reading FITS…" : "Open FITS"}
        </Button>
        <input
          ref={fileInput}
          type="file"
          accept=".fits,.fit,.fts,.gz,application/fits,application/gzip"
          className="hidden"
          onChange={(event) => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = "";
            if (file) void importFile(file);
          }}
        />
      </header>

      {localImport.error ? (
        <p
          role="alert"
          className="rounded-lg border border-destructive/30 bg-card p-3 text-sm text-destructive"
        >
          {localImport.error}
        </p>
      ) : null}

      <div className="@container">
        <div className="grid min-w-0 items-start gap-5 @min-[49rem]:grid-cols-[19rem_minmax(0,1fr)]">
          <div className="grid min-w-0 gap-4">
            <ArchiveSearch onLoad={addDataset} />
            <DownloadHistory onLoad={addDataset} />
            <section
              aria-labelledby="datasets-heading"
              className="min-w-0 rounded-xl border bg-card"
            >
              <header className="flex items-center justify-between gap-3 px-4 py-3.5">
                <h2 id="datasets-heading" className="flex items-center gap-2 text-sm font-semibold">
                  <Files aria-hidden="true" className="size-4 text-primary" />
                  Datasets
                </h2>
                <span className="font-mono text-xs tabular-nums text-muted-foreground">
                  {datasets.length}
                </span>
              </header>
              {datasets.length > 0 ? (
                <ul className="max-h-72 divide-y overflow-y-auto border-t">
                  {datasets.map((item) => (
                    <li key={item.id} className="flex items-center gap-1 px-2 py-1.5">
                      <button
                        type="button"
                        aria-pressed={item.id === activeId}
                        className="min-w-0 flex-1 cursor-pointer rounded-md px-2 py-1.5 text-left outline-ring hover:bg-muted focus-visible:outline-2 aria-pressed:bg-sidebar-accent aria-pressed:text-sidebar-accent-foreground"
                        onClick={() =>
                          setWorkspace((previous) => ({ ...previous, activeId: item.id }))
                        }
                        title={item.file.name}
                      >
                        <span className="block truncate text-sm font-medium">
                          {datasetTitle(item)}
                        </span>
                        <span className="block truncate font-mono text-[0.6875rem] opacity-80">
                          {item.product?.mission ?? item.file.name}
                        </span>
                      </button>
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon-sm"
                        aria-label={`Remove ${item.file.name}`}
                        onClick={() => removeDataset(item.id)}
                      >
                        <X aria-hidden="true" />
                      </Button>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="border-t px-4 py-3 text-xs text-muted-foreground">
                  No FITS files loaded
                </p>
              )}
            </section>
          </div>

          <section
            aria-labelledby="plot-heading"
            className="min-w-0 overflow-hidden rounded-xl border bg-card"
          >
            <header className="flex items-start justify-between gap-3 border-b bg-sidebar/70 px-4 py-4 sm:px-5">
              <div className="min-w-0 space-y-1.5">
                <h2
                  id="plot-heading"
                  className="text-base leading-tight font-semibold wrap-anywhere"
                >
                  {dataset ? datasetTitle(dataset) : "Plot workspace"}
                </h2>
                {dataset ? (
                  <p className="font-mono text-xs break-all text-muted-foreground">
                    {dataset.file.name}
                  </p>
                ) : null}
              </div>
              {dataset ? (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="shrink-0"
                  onClick={() => saveFitsFile(dataset.file)}
                >
                  <Download aria-hidden="true" />
                  Save FITS
                </Button>
              ) : null}
            </header>
            {dataset ? (
              <Suspense
                fallback={
                  <p
                    role="status"
                    className="flex min-h-72 items-center justify-center gap-2 text-sm text-muted-foreground"
                  >
                    <Spinner aria-hidden="true" />
                    Preparing charts…
                  </p>
                }
              >
                <FluxCharts key={dataset.id} observation={dataset.observation} />
              </Suspense>
            ) : (
              <div className="studio-grid mx-3 mt-3 mb-3 grid min-h-[clamp(18rem,39vw,32rem)] place-items-center rounded-lg border p-4 sm:mx-4 sm:mt-4 sm:mb-4">
                <div className="max-w-64 rounded-lg border bg-background p-5 sm:p-6">
                  <Activity aria-hidden="true" className="mb-3 size-5 text-primary" />
                  <h3 className="text-lg leading-tight font-semibold tracking-tight">
                    Load an observation
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                    Load a MAST result, reopen a download, or open a local FITS file.
                  </p>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}

function datasetTitle({ file, product, observation }: Dataset) {
  return product?.target_name ?? observation.target ?? file.name;
}
