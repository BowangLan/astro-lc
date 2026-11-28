import { lazy, Suspense, useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import type { FitsObservation } from "./fits";
import { StudioWindow } from "./studio-window";

const PixelChart = lazy(() =>
  import("./pixel-chart").then((module) => ({ default: module.PixelChart })),
);

export function PixelWindow({
  observation,
  cadenceIndex,
  hasDataset,
  onShowMedian,
}: {
  observation?: FitsObservation | null;
  cadenceIndex: number | null;
  hasDataset: boolean;
  onShowMedian: () => void;
}) {
  const frames = observation?.pixelFrames;
  const time = cadenceIndex === null ? null : observation?.time[cadenceIndex];
  const timeCaption = time == null ? "Median frame" : `${time} · ${observation?.timeLabel}`;
  const pixels = useMemo(() => {
    if (!frames) return null;
    if (cadenceIndex === null) return frames.median;
    const frameSize = frames.width * frames.height;
    const start = frames.cadenceRows[cadenceIndex] * frameSize;
    return frames.values.subarray(start, start + frameSize);
  }, [cadenceIndex, frames]);

  return (
    <StudioWindow
      label="Pixels"
      actions={
        time != null && (
          <Button type="button" variant="ghost" size="xs" className="-my-1" onClick={onShowMedian}>
            Show median
          </Button>
        )
      }
    >
      {frames && pixels ? (
        <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1.5 px-2.5 py-2">
          <p
            aria-live="polite"
            className="truncate font-mono text-[0.6875rem] tabular-nums text-muted-foreground"
            title={timeCaption}
          >
            {timeCaption}
          </p>
          <Suspense
            fallback={
              <div
                role="status"
                aria-label="Preparing pixel chart"
                className="grid flex-1 place-items-center text-muted-foreground"
              >
                <Spinner aria-hidden="true" />
              </div>
            }
          >
            <PixelChart frames={frames} pixels={pixels} caption={timeCaption} />
          </Suspense>
        </div>
      ) : (
        <p className="grid flex-1 place-items-center px-3 text-center text-xs text-muted-foreground">
          {hasDataset ? "No pixel frames in this observation" : "No observation loaded"}
        </p>
      )}
    </StudioWindow>
  );
}
