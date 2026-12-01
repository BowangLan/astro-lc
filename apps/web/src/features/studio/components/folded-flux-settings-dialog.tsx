import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogTrigger,
} from "@/components/ui/dialog";
import type { PeriodAnalysisSettings } from "../model/period-analysis";
import {
  foldedFluxDraft,
  parseFoldedFluxSettings,
  piMensaeTutorialSettings,
} from "../model/folded-flux-settings";
import type { FoldedFluxDraft } from "../model/folded-flux-settings";

export function FoldedFluxSettingsDialog({
  settings,
  onApply,
}: {
  settings: PeriodAnalysisSettings;
  onApply: (settings: PeriodAnalysisSettings) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button type="button" size="xs" variant="outline">
          Fold Settings
        </Button>
      </DialogTrigger>
      <DialogContent className="max-h-[90dvh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Fold Settings</DialogTitle>
          <DialogDescription>
            Detrend, exclude time ranges, clip, fold, then average into phase bins. Times use the
            observation’s time reference in days.
          </DialogDescription>
        </DialogHeader>
        {open ? (
          <FoldedFluxSettingsForm
            settings={settings}
            onApply={(next) => {
              onApply(next);
              setOpen(false);
            }}
          />
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

function FoldedFluxSettingsForm({
  settings,
  onApply,
}: {
  settings: PeriodAnalysisSettings;
  onApply: (settings: PeriodAnalysisSettings) => void;
}) {
  const [draft, setDraft] = useState(() => foldedFluxDraft(settings));
  const [error, setError] = useState<string | null>(null);
  const fields: {
    key: keyof FoldedFluxDraft;
    label: string;
    placeholder: string;
    text?: boolean;
  }[] = [
    { key: "epoch", label: "Epoch (days)", placeholder: "Periodogram epoch" },
    { key: "binMinutes", label: "Bin size (minutes)", placeholder: "Unbinned" },
    { key: "windowLength", label: "Flatten window (cadences)", placeholder: "No flattening" },
    {
      key: "outlierSigma",
      label: "Clip after flattening (sigma)",
      placeholder: "No additional clipping",
    },
    {
      key: "excludeTimeRanges",
      label: "Exclude times (days)",
      placeholder: "1346, 1350; …",
      text: true,
    },
    { key: "qualityBitmask", label: "Quality rejection bitmask", placeholder: "4294967295" },
  ];
  return (
    <form
      className="grid gap-3"
      noValidate
      onSubmit={(event) => {
        event.preventDefault();
        try {
          onApply(parseFoldedFluxSettings(draft, settings));
        } catch (cause) {
          setError(cause instanceof Error ? cause.message : String(cause));
        }
      }}
    >
      <div className="grid gap-3 sm:grid-cols-2">
        {fields.map(({ key, label, placeholder, text }) => (
          <label key={key} className="grid gap-1 text-xs">
            {label}
            <Input
              name={key}
              type={text ? "text" : "number"}
              step="any"
              value={draft[key]}
              placeholder={placeholder}
              onChange={(event) => {
                setDraft((previous) => ({ ...previous, [key]: event.target.value }));
                setError(null);
              }}
            />
          </label>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">
        Quality bitmask applies when Hide Flagged Cadences is enabled. Use 17087 for Lightkurve’s
        TESS default. Post-flatten clipping replaces the active layer’s pre-flatten clipping. Bins
        show mean flux and RMS input uncertainties.
      </p>
      {error ? (
        <p role="alert" className="text-xs text-destructive">
          {error}
        </p>
      ) : null}
      <div className="flex flex-wrap justify-between gap-2">
        <Button
          type="button"
          variant="outline"
          onClick={() => onApply(piMensaeTutorialSettings(settings))}
        >
          Apply Pi Mensae tutorial
        </Button>
        <Button type="submit">Apply Settings</Button>
      </div>
      <p className="text-xs text-muted-foreground">
        The tutorial preset requires Sector 1 SPOC PDC flux: period 6.27 d, epoch 1325.504 d, window
        1001, exclude 1346–1350 d, clip 6σ, bin 5 min.{" "}
        <a
          className="underline"
          href="https://heasarc.gsfc.nasa.gov/docs/tess/HowToFindAnExoplanet-UserVersion.html"
          target="_blank"
          rel="noreferrer"
        >
          NASA tutorial
        </a>
      </p>
    </form>
  );
}
