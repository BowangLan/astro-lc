import { Check, Layers, Pause, Pencil, Play, X } from "lucide-react";
import { lazy, Suspense, useId, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { evaluateThresholdMask } from "@/lib/photometry/sap/sap-photometry";
import { CadenceReadout } from "./cadence-readout";
import { ActiveLayerTitle } from "./active-layer-title";
import type { FitsObservation, FitsPixelFrames } from "../model/fits";
import { canonicalPixels } from "../model/light-curve-layer";
import { PixelBrightnessChart } from "./pixel-brightness-chart";
import type { PixelSelection, PixelSelectionMode } from "../model/pixel-selection";
import { summarizeAperture } from "../model/saved-aperture";
import type { ApertureOrigin } from "../model/saved-aperture";
import { emptyApertures } from "../state/studio-store";
import type { ApertureDraft } from "../state/studio-store";
import { StudioWindow } from "./studio-window";
import { useActiveLayer } from "../hooks/use-active-layer";
import { useCadenceReadout } from "../hooks/use-cadence-readout";
import { useActiveDataset, useStudioActions, useStudioSelector } from "../hooks/use-studio-store";

const PixelChart = lazy(() =>
  import("./pixel-chart").then((module) => ({ default: module.PixelChart })),
);
const playbackSpeeds = [2, 4, 8, 16];
const format = new Intl.NumberFormat("en", { maximumSignificantDigits: 4 });

export function PixelWindow() {
  const dataset = useActiveDataset();
  const builderOpen = useStudioSelector((state) => state.apertureBuilder !== null);
  const editingApertureId = useStudioSelector(
    (state) => state.apertureBuilder?.editingAperture?.id ?? null,
  );
  const hasSelectedPixels = useStudioSelector((state) => state.selectedPixels.size > 0);
  const { layer: activeLayer, count: visibleLayerCount } = useActiveLayer();
  const { openApertureBuilder, openCreateLayerFromSelection } = useStudioActions();

  const observation = dataset?.observation;
  const frames = observation?.pixelFrames ?? null;
  const hasDataset = Boolean(dataset);
  const focusedAperture =
    activeLayer?.pixelDisplayMask != null ? { pixels: activeLayer.pixelDisplayMask } : null;

  return (
    <StudioWindow
      label="Pixels"
      titleAccessory={
        <ActiveLayerTitle
          layer={activeLayer}
          visibleLayerCount={visibleLayerCount}
          hasDataset={hasDataset}
        />
      }
      actions={
        frames && !builderOpen ? (
          <div className="flex items-center gap-1">
            {hasSelectedPixels ? (
              <Button
                type="button"
                variant="ghost"
                size="xs"
                className="-my-1"
                onClick={openCreateLayerFromSelection}
              >
                Layer from Selection
              </Button>
            ) : null}
            <Button
              type="button"
              variant="ghost"
              size="xs"
              className="-my-1"
              onClick={() => openApertureBuilder(null)}
            >
              Define Aperture
            </Button>
          </div>
        ) : undefined
      }
    >
      {frames && dataset ? (
        <div className="@container flex min-h-0 min-w-0 flex-1 flex-col gap-1.5 overflow-y-auto px-2.5 py-2">
          {builderOpen ? (
            <ApertureBuilderView
              key={`${dataset.id}-${editingApertureId ?? "new"}`}
              frames={frames}
            />
          ) : (
            <PixelInspectView
              key={dataset.id}
              frames={frames}
              observation={observation}
              focusedAperture={focusedAperture}
            />
          )}
        </div>
      ) : (
        <p className="grid flex-1 place-items-center px-3 text-center text-xs text-muted-foreground">
          {hasDataset ? "No pixel frames in this observation" : "No observation loaded"}
        </p>
      )}
    </StudioWindow>
  );
}

function PixelChartFallback() {
  return (
    <div
      role="status"
      aria-label="Preparing pixel chart"
      className="grid flex-1 place-items-center text-muted-foreground"
    >
      <Spinner aria-hidden="true" />
    </div>
  );
}

function ApertureBuilderView({ frames }: { frames: FitsPixelFrames }) {
  const dataset = useActiveDataset();
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const previewPixels = useStudioSelector((state) => state.aperturePreview);
  const editingAperture = useStudioSelector(
    (state) => state.apertureBuilder?.editingAperture ?? null,
  );
  const { cancelApertureBuilder, setAperturePreview, saveAperture } = useStudioActions();
  const nextApertureNumber = dataset?.nextApertureId ?? 1;

  const nameId = useId();
  const sigmaId = useId();
  const centerId = useId();

  const [nameText, setNameText] = useState(
    () => editingAperture?.name ?? `Aperture ${nextApertureNumber}`,
  );
  const [sigmaText, setSigmaText] = useState(() =>
    editingAperture?.origin.kind === "threshold" ? String(editingAperture.origin.threshold) : "3",
  );
  const [centerOnly, setCenterOnly] = useState(() =>
    editingAperture?.origin.kind === "threshold"
      ? editingAperture.origin.referencePixelMode === "center"
      : true,
  );
  const [originKind, setOriginKind] = useState<ApertureOrigin["kind"]>(() =>
    editingAperture ? editingAperture.origin.kind : "threshold",
  );
  const [edited, setEdited] = useState(() =>
    editingAperture
      ? editingAperture.origin.kind === "manual"
        ? false
        : editingAperture.origin.edited
      : false,
  );
  const [hoveredPixel, setHoveredPixel] = useState<number | null>(null);

  const sigma = sigmaText.trim() === "" ? NaN : Number(sigmaText);
  const validSigma = Number.isFinite(sigma) && sigma >= 0;

  const thresholdStats = useMemo(() => {
    if (!validSigma) return null;
    return evaluateThresholdMask(
      frames.median,
      frames.width,
      frames.height,
      sigma,
      centerOnly ? "center" : null,
      frames.values instanceof Float32Array,
    );
  }, [frames, sigma, validSigma, centerOnly]);

  const pipelineIndices = useMemo(() => {
    if (!frames.pipelineMask) return [];
    const indices: number[] = [];
    for (let i = 0; i < frames.pipelineMask.length; i++) {
      if (frames.pipelineMask[i]) indices.push(i);
    }
    return indices;
  }, [frames.pipelineMask]);

  const preview = useMemo(() => new Set(previewPixels ?? []), [previewPixels]);
  const displayedSelection = useMemo<PixelSelection>(
    () => new Map(Array.from(previewPixels ?? [], (index) => [index, "var(--color-sky-400)"])),
    [previewPixels],
  );

  function changeSigma(value: string) {
    setSigmaText(value);
    setOriginKind("threshold");
    setEdited(false);
    const next = value.trim() === "" ? NaN : Number(value);
    if (Number.isFinite(next) && next >= 0) {
      const nextStats = evaluateThresholdMask(
        frames.median,
        frames.width,
        frames.height,
        next,
        centerOnly ? "center" : null,
        frames.values instanceof Float32Array,
      );
      setAperturePreview(nextStats.indices);
    } else {
      setAperturePreview([]);
    }
  }

  function toggleCenterOnly(nextCenterOnly: boolean) {
    setCenterOnly(nextCenterOnly);
    setOriginKind("threshold");
    setEdited(false);
    if (validSigma) {
      const nextStats = evaluateThresholdMask(
        frames.median,
        frames.width,
        frames.height,
        sigma,
        nextCenterOnly ? "center" : null,
        frames.values instanceof Float32Array,
      );
      setAperturePreview(nextStats.indices);
    } else {
      setAperturePreview([]);
    }
  }

  function seedFromPipeline() {
    setOriginKind("pipeline");
    setEdited(false);
    setAperturePreview(pipelineIndices);
  }

  function seedFromSelection() {
    setOriginKind("manual");
    setEdited(false);
    setAperturePreview(canonicalPixels([...selectedPixels.keys()]));
  }

  function resetToThreshold() {
    setOriginKind("threshold");
    setEdited(false);
    setAperturePreview(thresholdStats?.indices ?? []);
  }

  function editPreview(indices: readonly number[], mode: PixelSelectionMode) {
    const eligible = indices.filter((index) => Number.isFinite(frames.median[index]));
    const next = new Set(mode === "replace" ? [] : preview);
    for (const index of eligible) {
      if (mode === "single" || mode === "toggle") {
        if (next.has(index)) next.delete(index);
        else next.add(index);
      } else {
        next.add(index);
      }
    }
    if (originKind === "threshold" || originKind === "pipeline") {
      setEdited(true);
    }
    setAperturePreview(canonicalPixels([...next]));
  }

  function buildDraft(): ApertureDraft {
    const name = nameText.trim() || `Aperture ${nextApertureNumber}`;
    const pixels = canonicalPixels([...preview]);
    let origin: ApertureOrigin;
    if (originKind === "threshold" && validSigma) {
      origin = {
        kind: "threshold",
        threshold: sigma,
        referencePixelMode: centerOnly ? "center" : "all",
        edited,
      };
    } else if (originKind === "pipeline") {
      origin = {
        kind: "pipeline",
        edited,
      };
    } else {
      origin = { kind: "manual" };
    }
    return {
      ...(editingAperture ? { id: editingAperture.id } : {}),
      name,
      pixels,
      origin,
    };
  }

  const unitSuffix = frames.unit ? ` ${frames.unit}` : "";
  const pixelCountLabel = `${preview.size} ${preview.size === 1 ? "pixel" : "pixels"}`;
  const originSuffix =
    originKind === "pipeline"
      ? edited
        ? " · pipeline · edited"
        : " · pipeline"
      : originKind === "manual"
        ? " · manual"
        : edited
          ? " · edited"
          : "";
  const emptyThresholdSuffix =
    originKind === "threshold" && !edited && !preview.size
      ? " · No pixels above this threshold"
      : "";
  const statusText =
    validSigma && thresholdStats && Number.isFinite(thresholdStats.cutoff)
      ? `Cutoff ${format.format(thresholdStats.cutoff)}${unitSuffix} · ${pixelCountLabel}${originSuffix}${emptyThresholdSuffix}`
      : originKind !== "threshold"
        ? `${pixelCountLabel}${originSuffix}`
        : validSigma
          ? "No finite median pixels available"
          : "Enter a non-negative threshold";

  const canResetToThreshold = (edited || originKind !== "threshold") && validSigma;
  const saveDisabled = !preview.size || (!validSigma && originKind === "threshold" && !edited);

  return (
    <>
      <div className="flex shrink-0 flex-col gap-1.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <label htmlFor={nameId} className="sr-only">
            Aperture name
          </label>
          <input
            id={nameId}
            type="text"
            value={nameText}
            placeholder={`Aperture ${nextApertureNumber}`}
            onChange={(event) => setNameText(event.currentTarget.value)}
            className="h-6 min-w-28 flex-1 rounded-md border border-input bg-background px-2 text-xs outline-ring focus-visible:outline-2 dark:bg-input/30"
          />
          <div className="flex shrink-0 flex-wrap items-center gap-1">
            <Button type="button" size="xs" variant="ghost" onClick={cancelApertureBuilder}>
              Cancel
            </Button>
            <Button
              type="button"
              size="xs"
              variant="outline"
              disabled={saveDisabled}
              onClick={() => saveAperture(buildDraft())}
            >
              Save Aperture
            </Button>
            <Button
              type="button"
              size="xs"
              disabled={saveDisabled}
              variant="outline"
              onClick={() => saveAperture(buildDraft(), { createLayer: true })}
            >
              New Layer…
            </Button>
            <Button
              type="button"
              size="xs"
              disabled={saveDisabled || !dataset?.activeLayerId}
              onClick={() => saveAperture(buildDraft(), { applyToLayer: true })}
            >
              Apply to Active Layer
            </Button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <label htmlFor={sigmaId} className="shrink-0">
            Threshold
          </label>
          <input
            id={sigmaId}
            aria-label="Threshold in MAD sigma"
            type="range"
            min="0"
            max={Math.max(20, validSigma ? sigma : 20)}
            step="0.1"
            value={validSigma ? sigma : 3}
            onChange={(event) => changeSigma(event.currentTarget.value)}
            className="min-w-16 flex-1 accent-primary"
          />
          <input
            aria-label="Threshold value in MAD sigma"
            type="number"
            min="0"
            step="0.1"
            value={sigmaText}
            onChange={(event) => changeSigma(event.currentTarget.value)}
            className="h-6 w-16 rounded-md border border-input bg-background px-1.5 tabular-nums outline-ring focus-visible:outline-2 dark:bg-input/30"
          />
          <span>σ</span>
        </div>

        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <label htmlFor={centerId} className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              id={centerId}
              type="checkbox"
              checked={centerOnly}
              onChange={(event) => toggleCenterOnly(event.currentTarget.checked)}
              className="accent-primary"
            />
            <span>Connected to center</span>
          </label>
          {pipelineIndices.length > 0 ? (
            <Button type="button" size="xs" variant="outline" onClick={seedFromPipeline}>
              Pipeline
            </Button>
          ) : null}
          {selectedPixels.size > 0 ? (
            <Button type="button" size="xs" variant="outline" onClick={seedFromSelection}>
              From Selection ({selectedPixels.size})
            </Button>
          ) : null}
          {canResetToThreshold ? (
            <Button type="button" size="xs" variant="ghost" onClick={resetToThreshold}>
              Reset to Threshold
            </Button>
          ) : null}
        </div>

        <div className="flex min-w-0 items-center gap-2 text-muted-foreground">
          <span className="min-w-0 flex-1 truncate" aria-live="polite" title={statusText}>
            {statusText}
          </span>
        </div>

        <details className="text-muted-foreground">
          <summary className="cursor-pointer">Threshold Details</summary>
          <span>
            Median{" "}
            {thresholdStats && Number.isFinite(thresholdStats.median)
              ? format.format(thresholdStats.median)
              : "—"}{" "}
            · 1.4826×MAD{" "}
            {thresholdStats && Number.isFinite(thresholdStats.sigmaScale)
              ? format.format(thresholdStats.sigmaScale)
              : "—"}{" "}
            (MAD{" "}
            {thresholdStats && Number.isFinite(thresholdStats.mad)
              ? format.format(thresholdStats.mad)
              : "—"}
            ){unitSuffix}
          </span>
        </details>
      </div>

      <div className="grid min-h-28 min-w-0 flex-1 grid-cols-1 gap-2 @min-[15rem]:grid-cols-2">
        <Suspense fallback={<PixelChartFallback />}>
          <div className="flex min-h-24 min-w-0 flex-1">
            <PixelChart
              frames={frames}
              pixels={frames.median}
              caption="Median frame"
              selectedPixels={displayedSelection}
              onSelectPixels={editPreview}
              highlightedIndex={hoveredPixel}
              onHoverPixel={setHoveredPixel}
            />
          </div>
        </Suspense>
        <div className="flex min-h-24 min-w-0 flex-1">
          <PixelBrightnessChart
            values={frames.median}
            width={frames.width}
            unit={frames.unit}
            selected={preview}
            cutoff={thresholdStats?.cutoff ?? NaN}
            hovered={hoveredPixel}
            onHover={setHoveredPixel}
            onToggle={(index) => editPreview([index], "toggle")}
          />
        </div>
      </div>
    </>
  );
}

function PixelPlaybackBar({
  frames,
  observation,
}: {
  frames: FitsPixelFrames;
  observation?: FitsObservation | null;
}) {
  const cadenceIndex = useStudioSelector((state) => state.cadenceIndex);
  const isPlaying = useStudioSelector((state) => state.isPlaying);
  const playbackFps = useStudioSelector((state) => state.playbackFps);
  const { togglePlayback, setPlaybackFps, selectCadence } = useStudioActions();

  const cadence = useCadenceReadout(observation?.time, cadenceIndex, selectCadence);
  const playbackLabel = isPlaying ? "Pause Playback" : "Play Frames";

  return (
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
            onClick={togglePlayback}
          >
            {isPlaying ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
          </Button>
          <select
            aria-label="Playback speed"
            value={playbackFps}
            onChange={(event) => setPlaybackFps(Number(event.currentTarget.value))}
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
  );
}

function PixelInspectCanvas({
  frames,
  observation,
  aperturePixels,
  aperturePreviewLabel,
}: {
  frames: FitsPixelFrames;
  observation?: FitsObservation | null;
  aperturePixels?: readonly number[];
  aperturePreviewLabel?: string;
}) {
  const cadenceIndex = useStudioSelector((state) => state.cadenceIndex);
  const selectedPixels = useStudioSelector((state) => state.selectedPixels);
  const { selectPixels } = useStudioActions();

  const time = cadenceIndex === null ? undefined : observation?.time[cadenceIndex];
  const timeCaption = time == null ? "Median frame" : `${time} · ${observation?.timeLabel}`;
  const caption = aperturePreviewLabel
    ? `${timeCaption} · Aperture Preview: ${aperturePreviewLabel}`
    : timeCaption;

  const pixels = useMemo(() => {
    if (cadenceIndex === null) return frames.median;
    const frameSize = frames.width * frames.height;
    const start = frames.cadenceRows[cadenceIndex] * frameSize;
    return frames.values.subarray(start, start + frameSize);
  }, [cadenceIndex, frames]);

  return (
    <div className="flex min-h-20 min-w-0 flex-1">
      <Suspense fallback={<PixelChartFallback />}>
        <div className="flex min-h-24 min-w-0 flex-1">
          <PixelChart
            frames={frames}
            pixels={pixels}
            caption={caption}
            selectedPixels={selectedPixels}
            aperturePixels={aperturePixels}
            onSelectPixels={selectPixels}
            highlightedIndex={null}
          />
        </div>
      </Suspense>
    </div>
  );
}

function PixelInspectView({
  frames,
  observation,
  focusedAperture,
}: {
  frames: FitsPixelFrames;
  observation?: FitsObservation | null;
  focusedAperture: { pixels?: readonly number[] } | null;
}) {
  const dataset = useActiveDataset();
  const { openApertureBuilder, removeAperture, openCreateLayerFromAperture, saveAperture } =
    useStudioActions();
  const savedApertures = dataset?.apertures ?? emptyApertures;

  const [hoveredApertureId, setHoveredApertureId] = useState<number | null>(null);
  const [pinnedApertureId, setPinnedApertureId] = useState<number | null>(null);

  const hoveredAperture =
    hoveredApertureId !== null
      ? (savedApertures.find((aperture) => aperture.id === hoveredApertureId) ?? null)
      : null;
  const pinnedAperture =
    pinnedApertureId !== null
      ? (savedApertures.find((aperture) => aperture.id === pinnedApertureId) ?? null)
      : null;
  const inspectedAperture = hoveredAperture ?? pinnedAperture;
  const displayedAperture = inspectedAperture
    ? { pixels: inspectedAperture.pixels }
    : focusedAperture;

  function handleRemoveAperture(id: number) {
    if (pinnedApertureId === id) setPinnedApertureId(null);
    if (hoveredApertureId === id) setHoveredApertureId(null);
    removeAperture(id);
  }

  return (
    <>
      <PixelPlaybackBar frames={frames} observation={observation} />

      {savedApertures.length > 0 ? (
        <div
          role="region"
          aria-label="Saved apertures"
          className="flex shrink-0 flex-wrap items-center gap-1"
        >
          {savedApertures.map((aperture) => {
            const isPinned = pinnedAperture?.id === aperture.id;
            const summary = summarizeAperture(aperture);
            return (
              <div
                key={aperture.id}
                className={`inline-flex max-w-full items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[0.7rem] transition-colors ${
                  isPinned
                    ? "border-primary/60 bg-primary/10 text-foreground"
                    : "border-border bg-muted/40 text-foreground"
                }`}
              >
                <button
                  type="button"
                  aria-pressed={isPinned}
                  title={summary}
                  onPointerEnter={() => setHoveredApertureId(aperture.id)}
                  onPointerLeave={() =>
                    setHoveredApertureId((current) => (current === aperture.id ? null : current))
                  }
                  onFocus={() => setHoveredApertureId(aperture.id)}
                  onBlur={() =>
                    setHoveredApertureId((current) => (current === aperture.id ? null : current))
                  }
                  onClick={() =>
                    setPinnedApertureId((current) => (current === aperture.id ? null : aperture.id))
                  }
                  className="inline-flex min-w-0 items-center gap-1 rounded-sm px-0.5 text-left outline-ring focus-visible:outline-2"
                >
                  <span className="truncate font-medium">{aperture.name}</span>
                  <span className="shrink-0 text-muted-foreground tabular-nums">
                    {aperture.pixels.length} px
                  </span>
                </button>
                <button
                  type="button"
                  aria-label={`Apply ${aperture.name} to active layer`}
                  title="Apply to Active Layer"
                  disabled={!dataset?.activeLayerId}
                  onClick={() => {
                    saveAperture(aperture, { applyToLayer: true });
                    setPinnedApertureId(null);
                    setHoveredApertureId(null);
                  }}
                  className="inline-flex size-4 shrink-0 items-center justify-center rounded-sm text-muted-foreground outline-ring hover:bg-muted hover:text-foreground focus-visible:outline-2 disabled:opacity-50"
                >
                  <Check className="size-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label={`Create layer from ${aperture.name}`}
                  title={`Create layer from ${aperture.name}`}
                  onClick={() => openCreateLayerFromAperture(aperture)}
                  className="inline-flex size-4 shrink-0 items-center justify-center rounded-sm text-muted-foreground outline-ring hover:bg-muted hover:text-foreground focus-visible:outline-2"
                >
                  <Layers className="size-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label={`Edit ${aperture.name} in builder`}
                  title={`Edit ${aperture.name}`}
                  onClick={() => openApertureBuilder(aperture)}
                  className="inline-flex size-4 shrink-0 items-center justify-center rounded-sm text-muted-foreground outline-ring hover:bg-muted hover:text-foreground focus-visible:outline-2"
                >
                  <Pencil className="size-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label={`Remove ${aperture.name}`}
                  title={`Remove ${aperture.name}`}
                  onClick={() => handleRemoveAperture(aperture.id)}
                  className="inline-flex size-4 shrink-0 items-center justify-center rounded-sm text-muted-foreground outline-ring hover:bg-muted hover:text-foreground focus-visible:outline-2"
                >
                  <X className="size-3" aria-hidden="true" />
                </button>
              </div>
            );
          })}
        </div>
      ) : null}

      {inspectedAperture ? (
        <p className="text-[0.7rem] text-muted-foreground" role="status">
          Aperture Preview: {inspectedAperture.name} · {inspectedAperture.pixels.length} Pixels
        </p>
      ) : null}

      <PixelInspectCanvas
        frames={frames}
        observation={observation}
        aperturePixels={displayedAperture?.pixels}
        aperturePreviewLabel={inspectedAperture?.name}
      />
    </>
  );
}
