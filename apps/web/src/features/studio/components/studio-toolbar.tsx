import { ArrowUpRight, Download, FileUp, Orbit } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { saveFitsFile } from "@/features/archive-search/api";
import { ArchiveSearch } from "@/features/archive-search/archive-search";
import { FitsInspector } from "./fits-inspector";
import { useActiveDataset, useStudioActions } from "../hooks/use-studio-store";

export function StudioToolbar() {
  const dataset = useActiveDataset();
  const { addDataset } = useStudioActions();
  const [localImport, setLocalImport] = useState<{ pending: boolean; error?: string }>({
    pending: false,
  });
  const importController = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => () => importController.current?.abort(), []);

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

  return (
    <>
      <header className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1.5 border-b px-3 py-2">
        <div className="mr-1 flex items-center gap-1.5 border-r pr-3 text-xs font-medium">
          <Orbit aria-hidden="true" className="size-4 text-muted-foreground" />
          <span className="hidden sm:inline">Astro LC</span>
        </div>
        <ArchiveSearch onLoad={addDataset} />
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={localImport.pending}
          onClick={() => fileInput.current?.click()}
        >
          {localImport.pending ? <Spinner aria-hidden="true" /> : <FileUp aria-hidden="true" />}
          {localImport.pending ? "Reading FITS…" : "Open FITS"}
        </Button>
        <input
          ref={fileInput}
          type="file"
          accept=".fits,.fit,.fts,.gz,.fz,application/fits,image/fits,application/gzip"
          className="hidden"
          onChange={(event) => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = "";
            if (file) void importFile(file);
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
      {localImport.error ? (
        <p role="alert" className="border-b px-3 py-2 text-xs wrap-anywhere text-destructive">
          {localImport.error}
        </p>
      ) : null}
    </>
  );
}
