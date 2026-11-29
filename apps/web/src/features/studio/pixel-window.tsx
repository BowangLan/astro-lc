import { Pause, Play } from "lucide-react";
import { lazy, Suspense, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { CadenceReadout } from "./cadence-readout";
import { useCadenceReadout } from "./use-cadence-readout";
import { selectBrightPixels } from "./aperture-photometry";
import type { FitsObservation } from "./fits";
import type { ApertureLayer } from "./aperture-layer";
import { PixelBrightnessChart } from "./pixel-brightness-chart";
import type { PixelSelection, PixelSelectionMode } from "./pixel-selection";
import { StudioWindow } from "./studio-window";

const PixelChart = lazy(() =>
  import("./pixel-chart").then((module) => ({ default: module.PixelChart })),
);
const playbackSpeeds = [2, 4, 8, 16];
const format = new Intl.NumberFormat("en", { maximumSignificantDigits: 4 });

export function PixelWindow({
  observation,
  cadenceIndex,
  hasDataset,
  isPlaying,
  playbackFps,
  onTogglePlayback,
  onChangePlaybackFps,
  onShowMedian,
  onRestoreCadence,
  selectedPixels,
  onSelectPixels,
  previewPixels,
  focusedAperture,
  activeLayer,
  visibleLayerCount,
  onPreviewPixelsChange,
  onApplyAperture,
}: {
  observation?: FitsObservation | null;
  cadenceIndex: number | null;
  hasDataset: boolean;
  isPlaying: boolean;
  playbackFps: number;
  onTogglePlayback: () => void;
  onChangePlaybackFps: (fps: number) => void;
  onShowMedian: () => void;
  onRestoreCadence: (index: number | null) => void;
  selectedPixels: PixelSelection;
  onSelectPixels: (indices: readonly number[], mode: PixelSelectionMode) => void;
  previewPixels: readonly number[] | null;
  focusedAperture: ApertureLayer | null;
  activeLayer: { label: string; color: string } | null;
  visibleLayerCount: number;
  onPreviewPixelsChange: (indices: readonly number[] | null) => void;
  onApplyAperture: (indices: readonly number[]) => void;
}) {
  const [autoSelect, setAutoSelect] = useState(false);
  const [sigmaText, setSigmaText] = useState("10");
  const [edited, setEdited] = useState(false);
  const [hoveredPixel, setHoveredPixel] = useState<number | null>(null);
  const previousCadence = useRef<number | null>(null);
  const frames = observation?.pixelFrames;
  const cadence = useCadenceReadout(observation?.time, cadenceIndex, onRestoreCadence);
  const time = cadence.time;
  const timeCaption =
    autoSelect || time == null ? "Median frame" : `${time} · ${observation?.timeLabel}`;
  const playbackLabel = isPlaying ? "Pause playback" : "Play frames";
  const sigma = sigmaText.trim() === "" ? NaN : Number(sigmaText);
  const result = useMemo(
    () => (frames ? selectBrightPixels(frames.median, sigma) : null),
    [frames, sigma],
  );
  const pixels = useMemo(() => {
    if (!frames) return null;
    if (autoSelect || cadenceIndex === null) return frames.median;
    const frameSize = frames.width * frames.height;
    const start = frames.cadenceRows[cadenceIndex] * frameSize;
    return frames.values.subarray(start, start + frameSize);
  }, [autoSelect, cadenceIndex, frames]);
  const preview = useMemo(() => new Set(previewPixels ?? []), [previewPixels]);
  const displayedSelection = useMemo<PixelSelection>(
    () =>
      autoSelect
        ? new Map(Array.from(previewPixels ?? [], (index) => [index, "var(--color-sky-400)"]))
        : selectedPixels,
    [autoSelect, previewPixels, selectedPixels],
  );
  const displayedAperture = autoSelect ? null : focusedAperture;

  function startAutoSelect() {
    if (!frames) return;
    setSigmaText("10");
    setEdited(false);
    setHoveredPixel(null);
    previousCadence.current = cadenceIndex;
    onShowMedian();
    onPreviewPixelsChange(selectBrightPixels(frames.median, 10).indices);
    setAutoSelect(true);
  }

  function changeSigma(value: string) {
    setSigmaText(value);
    const next = value.trim() === "" ? NaN : Number(value);
    if (frames && Number.isFinite(next) && next >= 0) {
      onPreviewPixelsChange(selectBrightPixels(frames.median, next).indices);
      setEdited(false);
    } else {
      onPreviewPixelsChange([]);
    }
  }

  function editPreview(indices: readonly number[], mode: PixelSelectionMode) {
    if (!frames) return;
    const eligible = indices.filter((index) => Number.isFinite(frames.median[index]));
    const next = new Set(mode === "replace" ? [] : preview);
    for (const index of eligible) {
      if (mode === "single" || mode === "toggle") {
        if (next.has(index)) next.delete(index);
        else next.add(index);
      } else next.add(index);
    }
    setEdited(true);
    onPreviewPixelsChange([...next]);
  }

  function cancel() {
    setAutoSelect(false);
    setHoveredPixel(null);
    onPreviewPixelsChange(null);
    onRestoreCadence(previousCadence.current);
  }

  function apply(indices: readonly number[]) {
    onApplyAperture(indices);
    setAutoSelect(false);
    setHoveredPixel(null);
  }

  const validSigma = Number.isFinite(sigma) && sigma >= 0;
  return (
    <StudioWindow
      label="Pixels"
      titleAccessory={
        activeLayer ? (
          <span className="inline-flex min-w-0 items-center gap-1.5" title={activeLayer.label}>
            <span
              aria-hidden="true"
              className="size-2 shrink-0 rounded-full"
              style={{ backgroundColor: activeLayer.color }}
            />
            <span className="truncate">{activeLayer.label}</span>
          </span>
        ) : visibleLayerCount === 0 && hasDataset ? (
          <span className="min-w-0 truncate">No visible layers</span>
        ) : null
      }
      actions={
        frames && !autoSelect ? (
          <div className="flex gap-1">
            <Button
              type="button"
              variant="ghost"
              size="xs"
              className="-my-1"
              onClick={startAutoSelect}
            >
              Auto-select
            </Button>
          </div>
        ) : undefined
      }
    >
      {frames && pixels ? (
        <div className="@container flex min-h-0 min-w-0 flex-1 flex-col gap-1.5 overflow-y-auto px-2.5 py-2">
          {autoSelect ? (
            <div className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs">
              <label htmlFor="pixel-sigma" className="shrink-0">
                Threshold
              </label>
              <input
                id="pixel-sigma"
                aria-label="Threshold in standard deviations"
                type="range"
                min="0"
                max={Math.max(20, validSigma ? sigma : 20)}
                step="0.1"
                value={validSigma ? sigma : 10}
                onChange={(event) => changeSigma(event.currentTarget.value)}
                className="min-w-16 flex-1 accent-primary"
              />
              <input
                aria-label="Threshold value in standard deviations"
                type="number"
                min="0"
                step="0.1"
                value={sigmaText}
                onChange={(event) => changeSigma(event.currentTarget.value)}
                className="h-7 w-16 rounded border bg-background px-1 tabular-nums"
              />
              <span>σ</span>
              <Button type="button" size="xs" variant="ghost" onClick={cancel}>
                Cancel
              </Button>
              <Button
                type="button"
                size="xs"
                disabled={!validSigma || !preview.size}
                onClick={() => apply([...preview])}
              >
                Use as aperture
              </Button>
              <div className="flex h-6 min-w-0 basis-full items-center gap-2 text-muted-foreground">
                <span
                  className="min-w-0 flex-1 truncate"
                  aria-live="polite"
                  title={
                    validSigma && result && Number.isFinite(result.cutoff)
                      ? `Cutoff ${format.format(result.cutoff)}${frames.unit ? ` ${frames.unit}` : ""} · ${preview.size} pixels${edited ? " · edited" : ""}${!preview.size && !edited ? " · No pixels above this threshold" : ""}`
                      : validSigma
                        ? "No finite median pixels available"
                        : "Enter a non-negative threshold"
                  }
                >
                  {validSigma && result && Number.isFinite(result.cutoff)
                    ? `Cutoff ${format.format(result.cutoff)}${frames.unit ? ` ${frames.unit}` : ""} · ${preview.size} pixels${edited ? " · edited" : ""}${!preview.size && !edited ? " · No pixels above this threshold" : ""}`
                    : validSigma
                      ? "No finite median pixels available"
                      : "Enter a non-negative threshold"}
                </span>
                <button
                  type="button"
                  className="shrink-0 underline invisible data-[visible=true]:visible"
                  data-visible={edited && validSigma}
                  tabIndex={edited && validSigma ? 0 : -1}
                  onClick={() => {
                    onPreviewPixelsChange(result?.indices ?? []);
                    setEdited(false);
                  }}
                >
                  Reset to threshold
                </button>
              </div>
              <details className="basis-full text-muted-foreground">
                <summary className="cursor-pointer">Threshold details</summary>
                <span>
                  Median{" "}
                  {result && Number.isFinite(result.median) ? format.format(result.median) : "—"} ·
                  Std. dev.{" "}
                  {result && Number.isFinite(result.standardDeviation)
                    ? format.format(result.standardDeviation)
                    : "—"}
                  {frames.unit ? ` ${frames.unit}` : ""}
                </span>
              </details>
            </div>
          ) : (
            <div className="flex min-w-0 shrink-0 items-center gap-1.5">
              <span className="min-w-0" aria-live={isPlaying ? "off" : "polite"}>
                <CadenceReadout
                  time={cadence.time}
                  onClear={cadenceIndex !== null ? cadence.clear : undefined}
                />
              </span>
              {frames.cadenceRows.length > 1 ? (
                <div className="ml-auto flex shrink-0 items-center gap-1.5">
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
                </div>
              ) : null}
            </div>
          )}
          <div
            className={
              autoSelect
                ? "grid min-h-28 min-w-0 flex-1 grid-cols-1 gap-2 @min-[15rem]:grid-cols-2"
                : "flex min-h-20 min-w-0 flex-1"
            }
          >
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
              <div className="flex min-h-24 min-w-0 flex-1">
                <PixelChart
                  frames={frames}
                  pixels={pixels}
                  caption={timeCaption}
                  selectedPixels={displayedSelection}
                  aperturePixels={displayedAperture?.pixels}
                  onSelectPixels={autoSelect ? editPreview : onSelectPixels}
                  highlightedIndex={autoSelect ? hoveredPixel : null}
                  onHoverPixel={autoSelect ? setHoveredPixel : undefined}
                />
              </div>
            </Suspense>
            {autoSelect ? (
              <div className="flex min-h-24 min-w-0 flex-1">
                <PixelBrightnessChart
                  values={frames.median}
                  width={frames.width}
                  unit={frames.unit}
                  selected={preview}
                  cutoff={result?.cutoff ?? NaN}
                  hovered={hoveredPixel}
                  onHover={setHoveredPixel}
                  onToggle={(index) => editPreview([index], "toggle")}
                />
              </div>
            ) : null}
          </div>
        </div>
      ) : (
        <p className="grid flex-1 place-items-center px-3 text-center text-xs text-muted-foreground">
          {hasDataset ? "No pixel frames in this observation" : "No observation loaded"}
        </p>
      )}
    </StudioWindow>
  );
}
