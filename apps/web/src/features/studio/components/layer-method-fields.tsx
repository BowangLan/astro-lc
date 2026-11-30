import { useId, useMemo, useState } from "react";
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { SapCentroidMethod, SapFluxMethod } from "@/lib/photometry/sap/sap-types";
import type { FitsObservation } from "../model/fits";
import { InlineMaskPicker } from "./inline-mask-picker";
import type { ObservationCapabilities } from "../model/layer-constraints";
import { canonicalPixels } from "../model/light-curve-layer";
import type {
  ActiveLayerConfig,
  CadenceMaskPolicy,
  MaskPreset,
  PldLayerConfig,
  SapLayerConfig,
  SffLayerConfig,
} from "../model/light-curve-layer";
import { resolveMaskPresetPixels } from "../model/saved-aperture";
import type { SavedAperture } from "../model/saved-aperture";

const selectClass =
  "h-8 w-full min-w-0 rounded-lg border border-input bg-transparent px-2.5 py-1 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-input/30";

function parseOptionalInt(value: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : NaN;
}

function parseBreakIndices(value: string): number[] | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  return trimmed.split(/[,\s]+/).map((part) => Number(part));
}

function pixelsEqual(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function findMatchingSavedApertureId(
  mask: MaskPreset,
  customPixels: readonly number[] | undefined,
  apertureLabel: string | undefined,
  savedApertures: readonly SavedAperture[],
): number | null {
  if (mask !== "custom" || !apertureLabel) return null;
  const canonical = canonicalPixels(customPixels);
  const matched = savedApertures.find(
    (aperture) =>
      aperture.name === apertureLabel && pixelsEqual(canonicalPixels(aperture.pixels), canonical),
  );
  return matched ? matched.id : null;
}

function maskPreviewLabel(mask: MaskPreset, apertureLabel?: string): string {
  if (mask === "custom") {
    return apertureLabel ? `Snapshot: ${apertureLabel}` : "Custom";
  }
  switch (mask) {
    case "default":
      return "Default";
    case "pipeline":
      return "Pipeline";
    case "threshold":
      return "Threshold (3σ MAD)";
    case "all":
      return "All Pixels";
    case "background":
      return "Background";
    case "empty":
      return "Empty";
  }
}

function MaskSelect<T extends MaskPreset | "auto">({
  id,
  label,
  value,
  options,
  capabilities,
  savedApertures,
  selectedSavedApertureId,
  autoOptionLabel = "Auto",
  onChange,
  onSelectSavedAperture,
}: {
  id: string;
  label: string;
  value: T;
  options: readonly T[];
  capabilities: ObservationCapabilities;
  savedApertures: readonly SavedAperture[];
  selectedSavedApertureId?: number | null;
  autoOptionLabel?: string;
  onChange: (mask: T) => void;
  onSelectSavedAperture: (aperture: SavedAperture) => void;
}) {
  const optionLabels: Record<MaskPreset | "auto", string> = {
    auto: autoOptionLabel,
    default: capabilities.hasPipelineMask ? "Default (Pipeline)" : "Default (Threshold Fallback)",
    pipeline: capabilities.isPipelineMaskEmpty ? "Pipeline (Empty in FITS)" : "Pipeline",
    threshold: "Threshold (3σ MAD)",
    all: "All Pixels",
    background: "Background (< Median)",
    empty: "Empty (None)",
    custom: "Custom Pixels",
  };

  const hasSelectedSaved =
    value === "custom" &&
    selectedSavedApertureId != null &&
    savedApertures.some((aperture) => aperture.id === selectedSavedApertureId);
  const selectValue = hasSelectedSaved ? `saved:${selectedSavedApertureId}` : value;

  const presetOptions = options.filter((option) => option !== "custom");
  const hasCustomOption = options.includes("custom" as T);

  return (
    <Field className="gap-1.5">
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <select
        id={id}
        aria-label={label}
        value={selectValue}
        onChange={(event) => {
          const next = event.currentTarget.value;
          if (next.startsWith("saved:")) {
            const apertureId = Number(next.slice("saved:".length));
            const found = savedApertures.find((aperture) => aperture.id === apertureId);
            if (found) onSelectSavedAperture(found);
            return;
          }
          onChange(next as T);
        }}
        className={selectClass}
      >
        {savedApertures.length > 0 ? (
          <>
            <optgroup label="Built-in Presets">
              {presetOptions.map((option) => (
                <option
                  key={option}
                  value={option}
                  disabled={option === "pipeline" && capabilities.isPipelineMaskEmpty}
                >
                  {optionLabels[option]}
                </option>
              ))}
            </optgroup>
            <optgroup label="Saved Apertures">
              {savedApertures.map((aperture) => (
                <option key={aperture.id} value={`saved:${aperture.id}`}>
                  {aperture.name} ({aperture.pixels.length} px)
                </option>
              ))}
            </optgroup>
            {hasCustomOption ? (
              <optgroup label="Custom">
                <option value="custom">{optionLabels.custom}</option>
              </optgroup>
            ) : null}
          </>
        ) : (
          options.map((option) => (
            <option
              key={option}
              value={option}
              disabled={option === "pipeline" && capabilities.isPipelineMaskEmpty}
            >
              {optionLabels[option]}
            </option>
          ))
        )}
      </select>
    </Field>
  );
}

function CadenceMaskField({
  id,
  value,
  capabilities,
  qualityName,
  onChange,
}: {
  id: string;
  value: CadenceMaskPolicy;
  capabilities: ObservationCapabilities;
  qualityName?: string;
  onChange: (value: CadenceMaskPolicy) => void;
}) {
  return (
    <Field className="gap-1.5">
      <FieldLabel htmlFor={id}>Cadence Mask</FieldLabel>
      <select
        id={id}
        aria-label="Cadence Mask"
        value={value}
        onChange={(event) => onChange(event.currentTarget.value as CadenceMaskPolicy)}
        className={selectClass}
      >
        <option value="all">All Input Cadences</option>
        <option value="unflagged" disabled={!capabilities.hasQuality}>
          {capabilities.hasQuality
            ? `Unflagged Only (${qualityName ?? "QUALITY"} = 0)`
            : "Unflagged Only (No QUALITY Column)"}
        </option>
      </select>
    </Field>
  );
}

export function LayerMethodFields({
  config,
  observation,
  capabilities,
  savedApertures,
  apertureLabel,
  onApertureLabelChange,
  selectedStudioPixels,
  breakIndexText,
  onBreakIndexTextChange,
  onOpenApertureBuilder,
  onChange,
}: {
  config: ActiveLayerConfig;
  observation: FitsObservation;
  capabilities: ObservationCapabilities;
  savedApertures: readonly SavedAperture[];
  apertureLabel?: string;
  onApertureLabelChange?: (label: string | undefined) => void;
  selectedStudioPixels?: readonly number[];
  breakIndexText: string;
  onBreakIndexTextChange: (text: string) => void;
  onOpenApertureBuilder?: () => void;
  onChange: (next: ActiveLayerConfig) => void;
}) {
  if (config.method === "sap") {
    return (
      <SapMethodFields
        config={config}
        observation={observation}
        capabilities={capabilities}
        savedApertures={savedApertures}
        apertureLabel={apertureLabel}
        onApertureLabelChange={onApertureLabelChange}
        selectedStudioPixels={selectedStudioPixels}
        onOpenApertureBuilder={onOpenApertureBuilder}
        onChange={onChange}
      />
    );
  }
  if (config.method === "pld") {
    return (
      <PldMethodFields
        config={config}
        observation={observation}
        capabilities={capabilities}
        savedApertures={savedApertures}
        apertureLabel={apertureLabel}
        onApertureLabelChange={onApertureLabelChange}
        selectedStudioPixels={selectedStudioPixels}
        onOpenApertureBuilder={onOpenApertureBuilder}
        onChange={onChange}
      />
    );
  }
  return (
    <SffMethodFields
      config={config}
      observation={observation}
      capabilities={capabilities}
      savedApertures={savedApertures}
      apertureLabel={apertureLabel}
      onApertureLabelChange={onApertureLabelChange}
      selectedStudioPixels={selectedStudioPixels}
      breakIndexText={breakIndexText}
      onBreakIndexTextChange={onBreakIndexTextChange}
      onOpenApertureBuilder={onOpenApertureBuilder}
      onChange={onChange}
    />
  );
}

function SapMethodFields({
  config,
  observation,
  capabilities,
  savedApertures,
  apertureLabel,
  onApertureLabelChange,
  selectedStudioPixels,
  onOpenApertureBuilder,
  onChange,
}: {
  config: SapLayerConfig;
  observation: FitsObservation;
  capabilities: ObservationCapabilities;
  savedApertures: readonly SavedAperture[];
  apertureLabel?: string;
  onApertureLabelChange?: (label: string | undefined) => void;
  selectedStudioPixels?: readonly number[];
  onOpenApertureBuilder?: () => void;
  onChange: (next: SapLayerConfig) => void;
}) {
  const id = useId();
  const frames = observation.pixelFrames;
  const update = (patch: Partial<SapLayerConfig>) => onChange({ ...config, ...patch });

  const matchedSavedApertureId = useMemo(
    () =>
      findMatchingSavedApertureId(
        config.apertureMask,
        config.customPixels,
        apertureLabel,
        savedApertures,
      ),
    [config.apertureMask, config.customPixels, apertureLabel, savedApertures],
  );

  const previewPixels = useMemo(
    () =>
      frames
        ? resolveMaskPresetPixels(frames, config.apertureMask, {
            customPixels: config.customPixels,
            threshold: Number.isFinite(config.threshold) ? config.threshold : 3,
          })
        : [],
    [frames, config.apertureMask, config.customPixels, config.threshold],
  );

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <MaskSelect
          id={`${id}-sap-mask`}
          label="Aperture Mask"
          value={config.apertureMask}
          options={["default", "pipeline", "threshold", "all", "background", "empty", "custom"]}
          capabilities={capabilities}
          savedApertures={savedApertures}
          selectedSavedApertureId={matchedSavedApertureId}
          onChange={(apertureMask) => {
            update({ apertureMask });
            onApertureLabelChange?.(undefined);
          }}
          onSelectSavedAperture={(aperture) => {
            update({ apertureMask: "custom", customPixels: canonicalPixels(aperture.pixels) });
            onApertureLabelChange?.(aperture.name);
          }}
        />
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sap-flux`}>Flux Method</FieldLabel>
          <select
            id={`${id}-sap-flux`}
            aria-label="Flux Method"
            value={config.fluxMethod}
            onChange={(event) => update({ fluxMethod: event.currentTarget.value as SapFluxMethod })}
            className={selectClass}
          >
            <option value="sum">Sum</option>
            <option value="median">Median</option>
            <option value="mean">Mean</option>
          </select>
        </Field>
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sap-centroid`}>Centroid Method</FieldLabel>
          <select
            id={`${id}-sap-centroid`}
            aria-label="Centroid Method"
            value={config.centroidMethod}
            onChange={(event) =>
              update({ centroidMethod: event.currentTarget.value as SapCentroidMethod })
            }
            className={selectClass}
          >
            <option value="moments">Moments</option>
            <option value="quadratic">Quadratic (3×3)</option>
          </select>
        </Field>
      </div>

      {frames ? (
        <InlineMaskPicker
          frames={frames}
          pixels={previewPixels}
          selectedStudioPixels={selectedStudioPixels}
          modeLabel={maskPreviewLabel(config.apertureMask, apertureLabel)}
          isPresetPreview={config.apertureMask !== "custom" || Boolean(apertureLabel)}
          onOpenApertureBuilder={onOpenApertureBuilder}
          onChange={(customPixels) => {
            update({ apertureMask: "custom", customPixels });
            onApertureLabelChange?.(undefined);
          }}
        />
      ) : null}
    </div>
  );
}

function PldMethodFields({
  config,
  observation,
  capabilities,
  savedApertures,
  apertureLabel,
  onApertureLabelChange,
  selectedStudioPixels,
  onOpenApertureBuilder,
  onChange,
}: {
  config: PldLayerConfig;
  observation: FitsObservation;
  capabilities: ObservationCapabilities;
  savedApertures: readonly SavedAperture[];
  apertureLabel?: string;
  onApertureLabelChange?: (label: string | undefined) => void;
  selectedStudioPixels?: readonly number[];
  onOpenApertureBuilder?: () => void;
  onChange: (next: PldLayerConfig) => void;
}) {
  const id = useId();
  const frames = observation.pixelFrames;
  const isK2 = capabilities.mission === "K2";
  const update = (patch: Partial<PldLayerConfig>) => onChange({ ...config, ...patch });
  const [pldSavedId, setPldSavedId] = useState<number | null>(null);
  const [bkgSavedId, setBkgSavedId] = useState<number | null>(null);

  const matchedSavedApertureId = useMemo(
    () =>
      findMatchingSavedApertureId(
        config.apertureMask,
        config.customPixels,
        apertureLabel,
        savedApertures,
      ),
    [config.apertureMask, config.customPixels, apertureLabel, savedApertures],
  );

  const previewPixels = useMemo(
    () =>
      frames
        ? resolveMaskPresetPixels(frames, config.apertureMask, {
            customPixels: config.customPixels,
            threshold: 3,
          })
        : [],
    [frames, config.apertureMask, config.customPixels],
  );

  const activePldSaved = useMemo(
    () =>
      config.pldApertureMask === "custom" && pldSavedId != null
        ? (savedApertures.find((aperture) => aperture.id === pldSavedId) ?? null)
        : null,
    [config.pldApertureMask, pldSavedId, savedApertures],
  );

  const activeBkgSaved = useMemo(
    () =>
      config.backgroundApertureMask === "custom" && bkgSavedId != null
        ? (savedApertures.find((aperture) => aperture.id === bkgSavedId) ?? null)
        : null,
    [config.backgroundApertureMask, bkgSavedId, savedApertures],
  );

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <MaskSelect
          id={`${id}-pld-target-mask`}
          label="Target Aperture Mask"
          value={config.apertureMask}
          options={["threshold", "default", "pipeline", "all", "custom"]}
          capabilities={capabilities}
          savedApertures={savedApertures}
          selectedSavedApertureId={matchedSavedApertureId}
          onChange={(apertureMask) => {
            update({ apertureMask });
            onApertureLabelChange?.(undefined);
          }}
          onSelectSavedAperture={(aperture) => {
            update({ apertureMask: "custom", customPixels: canonicalPixels(aperture.pixels) });
            onApertureLabelChange?.(aperture.name);
          }}
        />
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-pld-order`}>PLD Order</FieldLabel>
          <Input
            id={`${id}-pld-order`}
            type="number"
            min={1}
            step={1}
            placeholder={isK2 ? "Auto (3)" : "Auto (1)"}
            value={config.pldOrder ?? ""}
            onChange={(event) => update({ pldOrder: parseOptionalInt(event.currentTarget.value) })}
          />
        </Field>
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-pld-pca`}>PCA Components</FieldLabel>
          <Input
            id={`${id}-pld-pca`}
            type="number"
            min={1}
            step={1}
            placeholder={isK2 ? "Auto (16)" : "Auto (3)"}
            value={config.pcaComponents ?? ""}
            onChange={(event) =>
              update({ pcaComponents: parseOptionalInt(event.currentTarget.value) })
            }
          />
        </Field>
      </div>

      {frames ? (
        <InlineMaskPicker
          frames={frames}
          pixels={previewPixels}
          selectedStudioPixels={selectedStudioPixels}
          modeLabel={maskPreviewLabel(config.apertureMask, apertureLabel)}
          isPresetPreview={config.apertureMask !== "custom" || Boolean(apertureLabel)}
          onOpenApertureBuilder={onOpenApertureBuilder}
          onChange={(customPixels) => {
            update({ apertureMask: "custom", customPixels });
            onApertureLabelChange?.(undefined);
          }}
        />
      ) : null}

      <div className="flex flex-wrap gap-x-5 gap-y-2">
        <Label className="gap-2 text-xs">
          <input
            type="checkbox"
            checked={config.restoreTrend}
            onChange={(event) => update({ restoreTrend: event.currentTarget.checked })}
            className="size-3.5 accent-primary"
          />
          Restore Spline Trend
        </Label>
        <Label className="gap-2 text-xs">
          <input
            type="checkbox"
            checked={config.sparse}
            onChange={(event) => update({ sparse: event.currentTarget.checked })}
            className="size-3.5 accent-primary"
          />
          Sparse Spline Matrix
        </Label>
        <Label className="gap-2 text-xs">
          <input
            type="checkbox"
            checked={config.propagateErrors}
            onChange={(event) => update({ propagateErrors: event.currentTarget.checked })}
            className="size-3.5 accent-primary"
          />
          Propagate Errors (Monte Carlo)
        </Label>
      </div>

      <details className="rounded-lg border bg-muted/20 p-3">
        <summary className="cursor-pointer text-xs font-medium">Advanced PLD Parameters</summary>
        <div className="mt-3 space-y-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <MaskSelect
              id={`${id}-pld-reg-mask`}
              label="PLD Regressor Mask"
              value={config.pldApertureMask}
              options={["auto", "threshold", "pipeline", "all", "background", "empty", "custom"]}
              capabilities={capabilities}
              savedApertures={savedApertures}
              selectedSavedApertureId={activePldSaved?.id ?? null}
              autoOptionLabel={isK2 ? "Auto (Threshold for K2)" : "Auto (Empty for TESS/Kepler)"}
              onChange={(pldApertureMask) => {
                setPldSavedId(null);
                update({ pldApertureMask });
              }}
              onSelectSavedAperture={(aperture) => {
                setPldSavedId(aperture.id);
                update({
                  pldApertureMask: "custom",
                  pldCustomPixels: canonicalPixels(aperture.pixels),
                });
              }}
            />
            <MaskSelect
              id={`${id}-pld-bkg-mask`}
              label="Background Aperture Mask"
              value={config.backgroundApertureMask}
              options={["background", "all", "pipeline", "threshold", "empty", "custom"]}
              capabilities={capabilities}
              savedApertures={savedApertures}
              selectedSavedApertureId={activeBkgSaved?.id ?? null}
              onChange={(backgroundApertureMask) => {
                setBkgSavedId(null);
                update({ backgroundApertureMask });
              }}
              onSelectSavedAperture={(aperture) => {
                setBkgSavedId(aperture.id);
                update({
                  backgroundApertureMask: "custom",
                  backgroundCustomPixels: canonicalPixels(aperture.pixels),
                });
              }}
            />
          </div>

          {config.pldApertureMask === "custom" && frames ? (
            <div className="space-y-1">
              <p className="text-xs font-medium">Custom PLD Regressor Pixels</p>
              <InlineMaskPicker
                frames={frames}
                pixels={config.pldCustomPixels ?? []}
                selectedStudioPixels={selectedStudioPixels}
                modeLabel={activePldSaved ? `Snapshot: ${activePldSaved.name}` : "Custom"}
                isPresetPreview={Boolean(activePldSaved)}
                onChange={(pldCustomPixels) => {
                  setPldSavedId(null);
                  update({ pldApertureMask: "custom", pldCustomPixels });
                }}
              />
            </div>
          ) : null}

          {config.backgroundApertureMask === "custom" && frames ? (
            <div className="space-y-1">
              <p className="text-xs font-medium">Custom Background Pixels</p>
              <InlineMaskPicker
                frames={frames}
                pixels={config.backgroundCustomPixels ?? []}
                selectedStudioPixels={selectedStudioPixels}
                minPixels={0}
                modeLabel={activeBkgSaved ? `Snapshot: ${activeBkgSaved.name}` : "Custom"}
                isPresetPreview={Boolean(activeBkgSaved)}
                onChange={(backgroundCustomPixels) => {
                  setBkgSavedId(null);
                  update({ backgroundApertureMask: "custom", backgroundCustomPixels });
                }}
              />
            </div>
          ) : null}

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-pld-knots`}>Spline Knots</FieldLabel>
              <Input
                id={`${id}-pld-knots`}
                type="number"
                min={1}
                step={1}
                placeholder="Auto"
                value={config.splineNKnots ?? ""}
                onChange={(event) =>
                  update({ splineNKnots: parseOptionalInt(event.currentTarget.value) })
                }
              />
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-pld-degree`}>Spline Degree</FieldLabel>
              <Input
                id={`${id}-pld-degree`}
                type="number"
                min={1}
                step={1}
                value={config.splineDegree}
                onChange={(event) => update({ splineDegree: Number(event.currentTarget.value) })}
              />
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-pld-norm-bkg`}>Normalize Background</FieldLabel>
              <select
                id={`${id}-pld-norm-bkg`}
                aria-label="Normalize Background"
                value={
                  config.normalizeBackgroundPixels === null
                    ? "auto"
                    : config.normalizeBackgroundPixels
                      ? "true"
                      : "false"
                }
                onChange={(event) => {
                  const val = event.currentTarget.value;
                  update({ normalizeBackgroundPixels: val === "auto" ? null : val === "true" });
                }}
                className={selectClass}
              >
                <option value="auto">Auto</option>
                <option value="true">True</option>
                <option value="false">False</option>
              </select>
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-pld-sigma`}>Clip Sigma</FieldLabel>
              <Input
                id={`${id}-pld-sigma`}
                type="number"
                min={0}
                step="any"
                value={config.sigma}
                onChange={(event) => update({ sigma: Number(event.currentTarget.value) })}
              />
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-pld-niters`}>Clip Iterations</FieldLabel>
              <Input
                id={`${id}-pld-niters`}
                type="number"
                min={1}
                step={1}
                value={config.niters}
                onChange={(event) => update({ niters: Number(event.currentTarget.value) })}
              />
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-pld-seed`}>Random Seed</FieldLabel>
              <Input
                id={`${id}-pld-seed`}
                type="number"
                step={1}
                placeholder="Optional"
                value={config.randomSeed ?? ""}
                onChange={(event) =>
                  update({ randomSeed: parseOptionalInt(event.currentTarget.value) })
                }
              />
            </Field>
          </div>
          <CadenceMaskField
            id={`${id}-pld-cadence`}
            value={config.cadenceMask}
            capabilities={capabilities}
            qualityName={observation.quality?.name}
            onChange={(cadenceMask) => update({ cadenceMask })}
          />
        </div>
      </details>
    </div>
  );
}

function SffMethodFields({
  config,
  observation,
  capabilities,
  savedApertures,
  apertureLabel,
  onApertureLabelChange,
  selectedStudioPixels,
  breakIndexText,
  onBreakIndexTextChange,
  onOpenApertureBuilder,
  onChange,
}: {
  config: SffLayerConfig;
  observation: FitsObservation;
  capabilities: ObservationCapabilities;
  savedApertures: readonly SavedAperture[];
  apertureLabel?: string;
  onApertureLabelChange?: (label: string | undefined) => void;
  selectedStudioPixels?: readonly number[];
  breakIndexText: string;
  onBreakIndexTextChange: (text: string) => void;
  onOpenApertureBuilder?: () => void;
  onChange: (next: SffLayerConfig) => void;
}) {
  const id = useId();
  const frames = observation.pixelFrames;
  const update = (patch: Partial<SffLayerConfig>) => onChange({ ...config, ...patch });

  const matchedSavedApertureId = useMemo(
    () =>
      findMatchingSavedApertureId(
        config.apertureMask,
        config.customPixels,
        apertureLabel,
        savedApertures,
      ),
    [config.apertureMask, config.customPixels, apertureLabel, savedApertures],
  );

  const previewPixels = useMemo(
    () =>
      config.inputSource === "tpf" && frames
        ? resolveMaskPresetPixels(frames, config.apertureMask, {
            customPixels: config.customPixels,
            threshold: 3,
          })
        : [],
    [config.inputSource, frames, config.apertureMask, config.customPixels],
  );

  return (
    <div className="space-y-3">
      {capabilities.hasPixelFrames ? (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <MaskSelect
            id={`${id}-sff-mask`}
            label="Aperture Mask"
            value={config.apertureMask}
            options={["default", "pipeline", "threshold", "all", "custom"]}
            capabilities={capabilities}
            savedApertures={savedApertures}
            selectedSavedApertureId={matchedSavedApertureId}
            onChange={(apertureMask) => {
              update({ apertureMask });
              onApertureLabelChange?.(undefined);
            }}
            onSelectSavedAperture={(aperture) => {
              update({ apertureMask: "custom", customPixels: canonicalPixels(aperture.pixels) });
              onApertureLabelChange?.(aperture.name);
            }}
          />
          <Field className="gap-1.5">
            <FieldLabel htmlFor={`${id}-sff-flux`}>Flux Method</FieldLabel>
            <select
              id={`${id}-sff-flux`}
              aria-label="Flux Method"
              value={config.fluxMethod}
              onChange={(event) =>
                update({ fluxMethod: event.currentTarget.value as SapFluxMethod })
              }
              className={selectClass}
            >
              <option value="sum">Sum</option>
              <option value="median">Median</option>
              <option value="mean">Mean</option>
            </select>
          </Field>
          <Field className="gap-1.5">
            <FieldLabel htmlFor={`${id}-sff-centroid`}>Centroid Method</FieldLabel>
            <select
              id={`${id}-sff-centroid`}
              aria-label="Centroid Method"
              value={config.centroidMethod}
              onChange={(event) =>
                update({ centroidMethod: event.currentTarget.value as SapCentroidMethod })
              }
              className={selectClass}
            >
              <option value="moments">Moments</option>
              <option value="quadratic">Quadratic (3×3)</option>
            </select>
          </Field>
        </div>
      ) : (
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sff-series`}>Source Flux Column</FieldLabel>
          <select
            id={`${id}-sff-series`}
            aria-label="Source Flux Column"
            value={config.seriesName ?? ""}
            onChange={(event) => update({ seriesName: event.currentTarget.value })}
            className={selectClass}
          >
            {capabilities.seriesNames.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
          {observation.centroids ? (
            <FieldDescription>
              Using FITS centroid columns ({observation.centroids.source}1 /{" "}
              {observation.centroids.source}2).
            </FieldDescription>
          ) : null}
        </Field>
      )}

      {config.inputSource === "tpf" && frames ? (
        <InlineMaskPicker
          frames={frames}
          pixels={previewPixels}
          selectedStudioPixels={selectedStudioPixels}
          minPixels={2}
          modeLabel={maskPreviewLabel(config.apertureMask, apertureLabel)}
          isPresetPreview={config.apertureMask !== "custom" || Boolean(apertureLabel)}
          onOpenApertureBuilder={onOpenApertureBuilder}
          onChange={(customPixels) => {
            update({ apertureMask: "custom", customPixels });
            onApertureLabelChange?.(undefined);
          }}
        />
      ) : null}

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sff-windows`}>Windows</FieldLabel>
          <Input
            id={`${id}-sff-windows`}
            type="number"
            min={1}
            step={1}
            value={config.windows}
            onChange={(event) => update({ windows: Number(event.currentTarget.value) })}
          />
        </Field>
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sff-bins`}>Arclength Bins</FieldLabel>
          <Input
            id={`${id}-sff-bins`}
            type="number"
            min={2}
            step={1}
            value={config.bins}
            onChange={(event) => update({ bins: Number(event.currentTarget.value) })}
          />
        </Field>
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sff-timescale`}>Timescale (Days)</FieldLabel>
          <Input
            id={`${id}-sff-timescale`}
            type="number"
            min={0}
            step="any"
            value={config.timescale}
            onChange={(event) => update({ timescale: Number(event.currentTarget.value) })}
          />
        </Field>
        <Field className="gap-1.5">
          <FieldLabel htmlFor={`${id}-sff-degree`}>Spline Degree</FieldLabel>
          <Input
            id={`${id}-sff-degree`}
            type="number"
            min={1}
            step={1}
            value={config.degree}
            onChange={(event) => update({ degree: Number(event.currentTarget.value) })}
          />
        </Field>
      </div>

      <div className="flex flex-wrap gap-x-5 gap-y-2">
        <Label className="gap-2 text-xs">
          <input
            type="checkbox"
            checked={config.restoreTrend}
            onChange={(event) => update({ restoreTrend: event.currentTarget.checked })}
            className="size-3.5 accent-primary"
          />
          Restore Long-Term Trend
        </Label>
        <Label className="gap-2 text-xs">
          <input
            type="checkbox"
            checked={config.sparse}
            onChange={(event) => update({ sparse: event.currentTarget.checked })}
            className="size-3.5 accent-primary"
          />
          Sparse Spline Matrix
        </Label>
        <Label className="gap-2 text-xs">
          <input
            type="checkbox"
            checked={config.propagateErrors}
            onChange={(event) => update({ propagateErrors: event.currentTarget.checked })}
            className="size-3.5 accent-primary"
          />
          Propagate Errors (Monte Carlo)
        </Label>
      </div>

      <details className="rounded-lg border bg-muted/20 p-3">
        <summary className="cursor-pointer text-xs font-medium">Advanced SFF Parameters</summary>
        <div className="mt-3 space-y-3">
          <Field className="gap-1.5">
            <FieldLabel htmlFor={`${id}-sff-breaks`}>Break Indices (Optional)</FieldLabel>
            <Input
              id={`${id}-sff-breaks`}
              type="text"
              placeholder="e.g. 120, 450"
              value={breakIndexText}
              onChange={(event) => {
                const text = event.currentTarget.value;
                onBreakIndexTextChange(text);
                update({ breakindex: parseBreakIndices(text) });
              }}
            />
            <FieldDescription>
              Comma-separated cadence indices where natural breaks occur (0 to{" "}
              {Math.max(0, observation.time.length - 1)}).
            </FieldDescription>
          </Field>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-sff-sigma`}>Clip Sigma</FieldLabel>
              <Input
                id={`${id}-sff-sigma`}
                type="number"
                min={0}
                step="any"
                value={config.sigma}
                onChange={(event) => update({ sigma: Number(event.currentTarget.value) })}
              />
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-sff-niters`}>Clip Iterations</FieldLabel>
              <Input
                id={`${id}-sff-niters`}
                type="number"
                min={1}
                step={1}
                value={config.niters}
                onChange={(event) => update({ niters: Number(event.currentTarget.value) })}
              />
            </Field>
            <Field className="gap-1.5">
              <FieldLabel htmlFor={`${id}-sff-seed`}>Random Seed</FieldLabel>
              <Input
                id={`${id}-sff-seed`}
                type="number"
                step={1}
                placeholder="Optional"
                value={config.randomSeed ?? ""}
                onChange={(event) =>
                  update({ randomSeed: parseOptionalInt(event.currentTarget.value) })
                }
              />
            </Field>
          </div>
          <CadenceMaskField
            id={`${id}-sff-cadence`}
            value={config.cadenceMask}
            capabilities={capabilities}
            qualityName={observation.quality?.name}
            onChange={(cadenceMask) => update({ cadenceMask })}
          />
        </div>
      </details>
    </div>
  );
}
