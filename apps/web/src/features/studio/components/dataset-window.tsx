import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { datasetTitle } from "../state/studio-store";
import { StudioWindow } from "./studio-window";
import { useStudioActions, useStudioSelector } from "../hooks/use-studio-store";

export function DatasetWindow() {
  const datasets = useStudioSelector((state) => state.datasets);
  const activeId = useStudioSelector((state) => state.activeId);
  const { activateDataset, removeDataset } = useStudioActions();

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
                onClick={() => activateDataset(item.id)}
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
                onClick={() => removeDataset(item.id)}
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
