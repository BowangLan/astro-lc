import { lazy, Suspense } from "react";
import { Spinner } from "@/components/ui/spinner";
import { datasetTitle } from "../state/studio-store";
import { useActiveDataset } from "../hooks/use-studio-store";

const FluxCharts = lazy(() =>
  import("./flux-charts").then((module) => ({ default: module.FluxCharts })),
);

export function StudioChartPanel() {
  const dataset = useActiveDataset();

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
          <FluxCharts key={dataset.id} observation={dataset.observation} />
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
