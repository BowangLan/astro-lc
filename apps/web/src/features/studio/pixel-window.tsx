import { Pause, Play } from "lucide-react";
import { lazy, Suspense, useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import type { FitsObservation } from "./fits";
import type { PixelSelection, PixelSelectionMode } from "./pixel-selection";
import { StudioWindow } from "./studio-window";

const PixelChart = lazy(() =>
  import("./pixel-chart").then((module) => ({ default: module.PixelChart })),
);
const playbackSpeeds = [2, 4, 8, 16];

export function PixelWindow({
  observation,
  cadenceIndex,
  hasDataset,
  isPlaying,
  playbackFps,
  onTogglePlayback,
  onChangePlaybackFps,
  onShowMedian,
  selectedPixels,
  onSelectPixels,
}: {
  observation?: FitsObservation | null;
  cadenceIndex: number | null;
  hasDataset: boolean;
  isPlaying: boolean;
  playbackFps: number;
  onTogglePlayback: () => void;
  onChangePlaybackFps: (fps: number) => void;
  onShowMedian: () => void;
  selectedPixels: PixelSelection;
  onSelectPixels: (indices: readonly number[], mode: PixelSelectionMode) => void;
}) {
  const frames = observation?.pixelFrames;
  const time = cadenceIndex === null ? null : observation?.time[cadenceIndex];
  const timeCaption = time == null ? "Median frame" : `${time} · ${observation?.timeLabel}`;
  const playbackLabel = isPlaying ? "Pause playback" : "Play frames";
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
          <div className="flex min-w-0 shrink-0 items-center gap-1.5">
            {frames.cadenceRows.length > 1 ? (
              <>
                <Button
                  type="button"
                  variant="outline"
                  size="icon-xs"
                  aria-label={playbackLabel}
                  title={playbackLabel}
                  onClick={onTogglePlayback}
                >
                  {isPlaying ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
                </Button>
                <select
                  aria-label="Playback speed"
                  value={playbackFps}
                  onChange={(event) => onChangePlaybackFps(Number(event.currentTarget.value))}
                  className="h-6 shrink-0 rounded-md border border-input bg-background px-1 text-xs tabular-nums outline-ring focus-visible:outline-2 dark:bg-input/30"
                >
                  {playbackSpeeds.map((fps) => (
                    <option key={fps} value={fps}>
                      {fps} fps
                    </option>
                  ))}
                </select>
              </>
            ) : null}
            <p
              aria-live={isPlaying ? "off" : "polite"}
              className="min-w-0 truncate font-mono text-[0.6875rem] tabular-nums text-muted-foreground"
              title={timeCaption}
            >
              {timeCaption}
            </p>
          </div>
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
            <PixelChart
              frames={frames}
              pixels={pixels}
              caption={timeCaption}
              selectedPixels={selectedPixels}
              onSelectPixels={onSelectPixels}
            />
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
