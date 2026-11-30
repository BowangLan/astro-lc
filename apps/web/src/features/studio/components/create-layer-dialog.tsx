import { AlertTriangle, Lock } from "lucide-react";
import { useId, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Field, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import type { FitsObservation } from "../model/fits";
import { evaluateObservationCapabilities, validateLayerConfig } from "../model/layer-constraints";
import { LayerMethodFields } from "./layer-method-fields";
import {
  defaultLayerConfig,
  LIGHT_CURVE_METHODS,
  methodDescription,
  methodFullName,
  methodShortLabel,
} from "../model/light-curve-layer";
import type { ActiveLayerConfig, LightCurveMethod } from "../model/light-curve-layer";
import { snapshotApertureIntoConfig } from "../model/saved-aperture";
import type { SavedAperture } from "../model/saved-aperture";

const ACTIVE_METHODS: readonly ("sap" | "pld" | "sff")[] = ["sap", "pld", "sff"];

function observationSummary(observation: FitsObservation): string {
  const parts: string[] = [];
  if (observation.mission) parts.push(observation.mission);
  const meta = observation.metadata;
  if (meta?.quarter != null) parts.push(`Quarter ${meta.quarter}`);
  if (meta?.campaign != null) parts.push(`Campaign ${meta.campaign}`);
  if (meta?.sector != null) parts.push(`Sector ${meta.sector}`);
  if (meta?.channel != null) parts.push(`Channel ${meta.channel}`);
  if (observation.pixelFrames) {
    parts.push(`${observation.pixelFrames.width}×${observation.pixelFrames.height} Pixels`);
  } else {
    parts.push("1D Light Curve");
  }
  return parts.join(" · ") || "Loaded FITS Observation";
}

function defaultLayerName(method: "sap" | "pld" | "sff", nextLayerNumber: number): string {
  return `${methodShortLabel(method)} ${nextLayerNumber}`;
}

export function CreateLayerDialog({
  open,
  observation,
  nextLayerNumber,
  savedApertures,
  selectedPixels,
  initialConfig,
  initialName,
  initialAperture,
  onOpenChange,
  onOpenApertureBuilder,
  onCreate,
}: {
  open: boolean;
  observation: FitsObservation;
  nextLayerNumber: number;
  savedApertures: readonly SavedAperture[];
  selectedPixels?: readonly number[];
  initialConfig?: ActiveLayerConfig | null;
  initialName?: string;
  initialAperture?: SavedAperture | null;
  onOpenChange: (open: boolean) => void;
  onOpenApertureBuilder?: () => void;
  onCreate: (name: string, config: ActiveLayerConfig, apertureLabel?: string) => void;
}) {
  const capabilities = useMemo(() => evaluateObservationCapabilities(observation), [observation]);
  const initialMethod: "sap" | "pld" | "sff" = useMemo(() => {
    if (initialConfig && capabilities.methods[initialConfig.method].available) {
      return initialConfig.method;
    }
    return ACTIVE_METHODS.find((m) => capabilities.methods[m].available) ?? "sap";
  }, [initialConfig, capabilities]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      {open ? (
        <CreateLayerDialogBody
          key={`${initialMethod}-${initialName ?? ""}-${initialAperture?.id ?? ""}-${nextLayerNumber}`}
          observation={observation}
          capabilities={capabilities}
          nextLayerNumber={nextLayerNumber}
          savedApertures={savedApertures}
          selectedPixels={selectedPixels}
          initialMethod={initialMethod}
          initialConfig={initialConfig}
          initialName={initialName}
          initialAperture={initialAperture}
          onClose={() => onOpenChange(false)}
          onOpenApertureBuilder={onOpenApertureBuilder}
          onCreate={onCreate}
        />
      ) : null}
    </Dialog>
  );
}

function CreateLayerDialogBody({
  observation,
  capabilities,
  nextLayerNumber,
  savedApertures,
  selectedPixels,
  initialMethod,
  initialConfig,
  initialName,
  initialAperture,
  onClose,
  onOpenApertureBuilder,
  onCreate,
}: {
  observation: FitsObservation;
  capabilities: ReturnType<typeof evaluateObservationCapabilities>;
  nextLayerNumber: number;
  savedApertures: readonly SavedAperture[];
  selectedPixels?: readonly number[];
  initialMethod: "sap" | "pld" | "sff";
  initialConfig?: ActiveLayerConfig | null;
  initialName?: string;
  initialAperture?: SavedAperture | null;
  onClose: () => void;
  onOpenApertureBuilder?: () => void;
  onCreate: (name: string, config: ActiveLayerConfig, apertureLabel?: string) => void;
}) {
  const fieldId = useId();
  const [selectedMethod, setSelectedMethod] = useState<LightCurveMethod>(initialMethod);
  const [configs, setConfigs] = useState<Record<"sap" | "pld" | "sff", ActiveLayerConfig>>(() => {
    if (initialAperture && !initialConfig) {
      return {
        sap: snapshotApertureIntoConfig(defaultLayerConfig("sap", observation), initialAperture),
        pld: snapshotApertureIntoConfig(defaultLayerConfig("pld", observation), initialAperture),
        sff: snapshotApertureIntoConfig(defaultLayerConfig("sff", observation), initialAperture),
      };
    }
    return {
      sap:
        initialConfig?.method === "sap"
          ? initialConfig
          : defaultLayerConfig("sap", observation, selectedPixels),
      pld:
        initialConfig?.method === "pld"
          ? initialConfig
          : defaultLayerConfig("pld", observation, selectedPixels),
      sff:
        initialConfig?.method === "sff"
          ? initialConfig
          : defaultLayerConfig("sff", observation, selectedPixels),
    };
  });
  const [apertureLabels, setApertureLabels] = useState<
    Record<"sap" | "pld" | "sff", string | undefined>
  >(() =>
    initialAperture && !initialConfig
      ? {
          sap: initialAperture.name,
          pld: initialAperture.name,
          sff: observation.pixelFrames ? initialAperture.name : undefined,
        }
      : { sap: undefined, pld: undefined, sff: undefined },
  );
  const [name, setName] = useState(
    () => initialName ?? defaultLayerName(initialMethod, nextLayerNumber),
  );
  const nameEdited = useRef(Boolean(initialName));
  const [breakIndexText, setBreakIndexText] = useState(() =>
    initialConfig?.method === "sff" && initialConfig.breakindex?.length
      ? initialConfig.breakindex.join(", ")
      : "",
  );

  const methodStatus = capabilities.methods[selectedMethod];
  const activeConfig =
    selectedMethod === "sap" || selectedMethod === "pld" || selectedMethod === "sff"
      ? configs[selectedMethod]
      : null;

  const validationErrors = useMemo(() => {
    if (!activeConfig) {
      return [methodStatus.reason ?? "This method is not available yet."];
    }
    return validateLayerConfig(activeConfig, observation);
  }, [activeConfig, methodStatus.reason, observation]);

  function handleSelectMethod(method: LightCurveMethod) {
    setSelectedMethod(method);
    if (!nameEdited.current && (method === "sap" || method === "pld" || method === "sff")) {
      setName(defaultLayerName(method, nextLayerNumber));
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!activeConfig || validationErrors.length > 0) return;
    const trimmed = name.trim() || defaultLayerName(activeConfig.method, nextLayerNumber);
    const activeApertureLabel = apertureLabels[activeConfig.method];
    onCreate(trimmed, activeConfig, activeApertureLabel);
    onClose();
  }

  return (
    <DialogContent className="flex max-h-[85vh] flex-col sm:max-w-2xl">
      <DialogHeader>
        <DialogTitle>Create Light Curve Layer</DialogTitle>
        <DialogDescription className="wrap-anywhere">
          {observationSummary(observation)}
        </DialogDescription>
      </DialogHeader>

      <form noValidate onSubmit={handleSubmit} className="flex min-h-0 flex-1 flex-col gap-4">
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
          <div className="space-y-1.5">
            <span className="text-xs font-medium text-muted-foreground">Extraction Method</span>
            <div
              role="radiogroup"
              aria-label="Light curve extraction method"
              className="grid grid-cols-2 gap-2 sm:grid-cols-5"
            >
              {LIGHT_CURVE_METHODS.map((method) => {
                const status = capabilities.methods[method];
                const isSelected = selectedMethod === method;
                const badge = !status.fitsCompatible
                  ? method === "prf" && !capabilities.isKeplerOrK2
                    ? "Kepler/K2 Only"
                    : "Incompatible"
                  : status.integrationPending
                    ? "Later"
                    : status.warnings.length > 0
                      ? "Warning"
                      : null;

                return (
                  <button
                    key={method}
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    onClick={() => handleSelectMethod(method)}
                    className={[
                      "flex cursor-pointer flex-col items-start gap-1 rounded-lg border p-2 text-left transition-colors outline-ring focus-visible:outline-2",
                      isSelected
                        ? "border-primary bg-primary/10 text-foreground"
                        : status.available
                          ? "border-border bg-background hover:bg-muted/60"
                          : "border-border/70 bg-muted/30 text-muted-foreground hover:bg-muted/50",
                    ].join(" ")}
                  >
                    <div className="flex w-full items-center justify-between gap-1">
                      <span className="text-xs font-semibold">{methodShortLabel(method)}</span>
                      {!status.available ? (
                        <Lock aria-hidden="true" className="size-3 shrink-0 opacity-60" />
                      ) : status.warnings.length > 0 ? (
                        <AlertTriangle
                          aria-hidden="true"
                          className="size-3 shrink-0 text-amber-500"
                        />
                      ) : null}
                    </div>
                    <span className="line-clamp-2 text-[0.6875rem] leading-tight text-muted-foreground">
                      {badge ?? methodFullName(method)}
                    </span>
                  </button>
                );
              })}
            </div>
            <p className="text-xs text-muted-foreground">{methodDescription(selectedMethod)}</p>
          </div>

          {!methodStatus.available ? (
            <div
              role="status"
              className="rounded-lg border border-border bg-muted/40 p-3 text-xs text-muted-foreground"
            >
              <p className="font-medium text-foreground">
                {methodFullName(selectedMethod)} Unavailable
              </p>
              <p className="mt-1">{methodStatus.reason}</p>
              {methodStatus.warnings.length > 0 ? (
                <ul className="mt-2 list-disc space-y-1 pl-4">
                  {methodStatus.warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              ) : null}
            </div>
          ) : (
            <>
              {methodStatus.warnings.length > 0 ? (
                <div
                  role="status"
                  className="flex gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-xs text-foreground"
                >
                  <AlertTriangle
                    aria-hidden="true"
                    className="mt-0.5 size-3.5 shrink-0 text-amber-500"
                  />
                  <div className="space-y-1">
                    {methodStatus.warnings.map((warning) => (
                      <p key={warning}>{warning}</p>
                    ))}
                  </div>
                </div>
              ) : null}

              <Field className="gap-1.5">
                <FieldLabel htmlFor={`${fieldId}-name`}>Layer Name</FieldLabel>
                <Input
                  id={`${fieldId}-name`}
                  value={name}
                  maxLength={80}
                  required
                  onChange={(event) => {
                    setName(event.currentTarget.value);
                    nameEdited.current = true;
                  }}
                />
              </Field>

              {activeConfig ? (
                <LayerMethodFields
                  config={activeConfig}
                  observation={observation}
                  capabilities={capabilities}
                  savedApertures={savedApertures}
                  apertureLabel={apertureLabels[activeConfig.method]}
                  onApertureLabelChange={(label) =>
                    setApertureLabels((prev) => ({
                      ...prev,
                      [activeConfig.method]: label,
                    }))
                  }
                  selectedStudioPixels={selectedPixels}
                  breakIndexText={breakIndexText}
                  onBreakIndexTextChange={setBreakIndexText}
                  onOpenApertureBuilder={
                    onOpenApertureBuilder
                      ? () => {
                          onClose();
                          onOpenApertureBuilder();
                        }
                      : undefined
                  }
                  onChange={(next) =>
                    setConfigs((prev) => ({
                      ...prev,
                      [next.method]: next,
                    }))
                  }
                />
              ) : null}

              {validationErrors.length > 0 ? (
                <div className="space-y-1">
                  {validationErrors.map((error) => (
                    <FieldError key={error}>{error}</FieldError>
                  ))}
                </div>
              ) : null}
            </>
          )}
        </div>

        <DialogFooter>
          <DialogClose asChild>
            <Button type="button" variant="outline">
              Cancel
            </Button>
          </DialogClose>
          <Button type="submit" disabled={!methodStatus.available || validationErrors.length > 0}>
            Create Layer
          </Button>
        </DialogFooter>
      </form>
    </DialogContent>
  );
}
