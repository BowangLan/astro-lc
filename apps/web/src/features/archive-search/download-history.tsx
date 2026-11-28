import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, X } from "lucide-react";
import { useEffect, useRef } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { StudioWindow } from "@/features/studio/studio-window";
import { saveFitsFile } from "./api";
import type { LoadArchiveProduct } from "./api";
import { downloadHistoryOptions, getSavedDownload, removeSavedDownload } from "./history";
import type { DownloadHistoryEntry } from "./history";

const productTypes = {
  lightcurve: "Light curve",
  "target-pixel-file": "Pixel file",
  tesscut: "TESS cutout",
};

export function DownloadHistory({ onLoad }: { onLoad: LoadArchiveProduct }) {
  const history = useQuery(downloadHistoryOptions);
  const queryClient = useQueryClient();
  const controller = useRef<AbortController | null>(null);
  const action = useMutation({
    networkMode: "always",
    mutationFn: async ({
      entry,
      intent,
      signal,
    }: {
      entry: DownloadHistoryEntry;
      intent: "open" | "save" | "remove";
      signal: AbortSignal;
    }) => {
      if (intent === "remove") {
        await removeSavedDownload(entry.id);
        await queryClient.invalidateQueries({ queryKey: downloadHistoryOptions.queryKey });
        return;
      }

      const file = await getSavedDownload(entry.id);
      signal.throwIfAborted();
      if (!file) {
        void queryClient.invalidateQueries({ queryKey: downloadHistoryOptions.queryKey });
        throw new Error("This file is no longer in download history.");
      }
      if (intent === "save") saveFitsFile(file);
      else await onLoad(file, entry.product, signal, entry.id);
    },
  });

  useEffect(() => () => controller.current?.abort(), []);

  function run(entry: DownloadHistoryEntry, intent: "open" | "save" | "remove") {
    if (action.isPending) return;
    controller.current = new AbortController();
    action.mutate({ entry, intent, signal: controller.current.signal });
  }

  const entries = history.data ?? [];

  return (
    <StudioWindow label="Download history" count={history.data?.length}>
      {entries.length ? (
        <ul className="studio-list min-h-0 divide-y overflow-y-auto">
          {entries.map((entry) => {
            const title = entry.product.target_name ?? entry.filename;
            const details = [
              productTypes[entry.method],
              entry.product.mission,
              entry.cutoutSize ? `${entry.cutoutSize[1]} × ${entry.cutoutSize[0]} px` : null,
            ]
              .filter(Boolean)
              .join(" · ");
            const opening =
              action.isPending &&
              action.variables.intent === "open" &&
              action.variables.entry.id === entry.id;
            return (
              <li key={entry.id} className="flex items-center gap-1 px-2 py-1">
                <button
                  type="button"
                  className="min-w-0 flex-1 cursor-pointer rounded-md px-2 py-1 text-left outline-ring hover:bg-muted focus-visible:outline-2 disabled:cursor-default"
                  aria-label={`Open ${entry.filename} from download history`}
                  title={entry.filename}
                  disabled={action.isPending}
                  onClick={() => run(entry, "open")}
                >
                  <span className="block truncate text-sm font-medium">{title}</span>
                  {details ? (
                    <span className="block truncate text-xs text-muted-foreground">{details}</span>
                  ) : null}
                  {entry.filename !== title ? (
                    <span className="block truncate font-mono text-[0.6875rem] text-muted-foreground">
                      {entry.filename}
                    </span>
                  ) : null}
                </button>
                {opening ? (
                  <Spinner
                    role="status"
                    aria-label="Opening FITS file"
                    className="mx-1.5 size-3.5"
                  />
                ) : (
                  <Button
                    type="button"
                    size="icon-sm"
                    variant="ghost"
                    aria-label={`Save ${entry.filename}`}
                    title="Save FITS"
                    disabled={action.isPending}
                    onClick={() => run(entry, "save")}
                  >
                    <Download aria-hidden="true" />
                  </Button>
                )}
                <Button
                  type="button"
                  size="icon-sm"
                  variant="ghost"
                  aria-label={`Remove ${entry.filename} from download history`}
                  title="Remove from download history"
                  disabled={action.isPending}
                  onClick={() => run(entry, "remove")}
                >
                  <X aria-hidden="true" />
                </Button>
              </li>
            );
          })}
        </ul>
      ) : (
        <p role="status" className="px-3 py-2.5 text-xs text-muted-foreground">
          {history.isPending
            ? "Checking download history…"
            : history.isError
              ? "Download history is unavailable in this browser."
              : "No downloads yet."}
        </p>
      )}
      {action.isError ? (
        <p
          role="alert"
          className="shrink-0 border-t px-3 py-2.5 text-xs wrap-anywhere text-destructive"
        >
          {action.error instanceof Error
            ? action.error.message
            : "Could not access the saved FITS file."}
        </p>
      ) : null}
    </StudioWindow>
  );
}
