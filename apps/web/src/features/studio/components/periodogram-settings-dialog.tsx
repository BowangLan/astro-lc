import { Settings2 } from "lucide-react";
import { useId, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import type { PeriodSearchOptions } from "@/lib/periodogram/period-search/period-search-types";
import type { AnalysisChartMode } from "../model/period-analysis";
import { parsePeriodogramSettings, periodogramSettingsDraft } from "../model/periodogram-settings";
import type {
  PeriodogramSettingsDraft,
  PeriodogramSettingsErrors,
  PeriodogramSettingsField,
} from "../model/periodogram-settings";

const inputClass =
  "h-8 min-w-0 rounded-md border bg-background px-2 text-xs outline-ring focus-visible:outline-2";

interface PeriodogramSettingsProps {
  options: PeriodSearchOptions;
  hideFlagged: boolean;
  periodogramMode: AnalysisChartMode;
  onApply: (
    search: PeriodSearchOptions,
    hideFlagged: boolean,
    periodogramMode: AnalysisChartMode,
  ) => void;
}

export function PeriodogramSettingsDialog(props: PeriodogramSettingsProps) {
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button type="button" size="xs" variant="ghost" aria-label="Periodogram Settings">
          <Settings2 aria-hidden="true" /> Settings
        </Button>
      </DialogTrigger>
      <DialogContent className="max-h-[90dvh] overflow-y-auto sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Periodogram Settings</DialogTitle>
          <DialogDescription>
            Search and fold the active flux layer. Source measurements stay unchanged.
          </DialogDescription>
        </DialogHeader>
        {open ? <PeriodogramSettingsForm {...props} onClose={() => setOpen(false)} /> : null}
      </DialogContent>
    </Dialog>
  );
}

function PeriodogramSettingsForm({
  options,
  hideFlagged,
  periodogramMode,
  onApply,
  onClose,
}: PeriodogramSettingsProps & { onClose: () => void }) {
  const [draft, setDraft] = useState(() =>
    periodogramSettingsDraft(options, hideFlagged, periodogramMode),
  );
  const [errors, setErrors] = useState<PeriodogramSettingsErrors>({});
  const [methodFeedback, setMethodFeedback] = useState("");
  const methodHelpId = useId();
  function updateDraft<K extends keyof PeriodogramSettingsDraft>(
    field: K,
    value: PeriodogramSettingsDraft[K],
  ) {
    setDraft((previous) => ({ ...previous, [field]: value }));
    setErrors({});
  }
  return (
    <form
      noValidate
      onSubmit={(event) => {
        event.preventDefault();
        const parsed = parsePeriodogramSettings(draft, options);
        if (!parsed.valid) {
          setErrors(parsed.errors);
          const invalidFields = Object.keys(parsed.errors) as PeriodogramSettingsField[];
          for (const field of invalidFields) {
            const invalidInput = event.currentTarget.elements.namedItem(field);
            if (invalidInput instanceof HTMLInputElement) {
              const disclosure = invalidInput.closest("details");
              if (disclosure) disclosure.open = true;
            }
          }
          const firstField = invalidFields[0];
          const input = event.currentTarget.elements.namedItem(firstField);
          if (input instanceof HTMLInputElement) {
            input.focus();
          }
          return;
        }
        onApply(parsed.search, parsed.hideFlagged, parsed.periodogramMode);
        onClose();
      }}
    >
      <div className="grid gap-4 py-2 text-sm">
        <label className="grid gap-1.5">
          Method
          <select
            name="method"
            className={inputClass}
            value={draft.method}
            aria-describedby={methodHelpId}
            onChange={(event) => {
              const method = event.target.value as PeriodSearchOptions["method"];
              const factor = method === "bls" ? "10" : "1";
              setDraft((previous) => ({ ...previous, method, frequencyFactor: factor }));
              setErrors({});
              setMethodFeedback(`Frequency factor reset to ${factor}.`);
            }}
          >
            <option value="bls">Box Least Squares (BLS)</option>
            <option value="lomb-scargle">Lomb–Scargle</option>
          </select>
          <span id={methodHelpId} className="text-xs text-muted-foreground">
            {draft.method === "bls" ? "Search for repeated dips." : "Fit floating-mean sinusoids."}
          </span>
        </label>
        <span role="status" className="sr-only">
          {methodFeedback}
        </span>
        <fieldset className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <legend className="mb-2">Period Range</legend>
          <NumericSetting
            name="minimumPeriod"
            label="Minimum Period (days)"
            value={draft.minimumPeriod}
            placeholder="Automatic"
            error={errors.minimumPeriod}
            onChange={(value) => updateDraft("minimumPeriod", value)}
          />
          <NumericSetting
            name="maximumPeriod"
            label="Maximum Period (days)"
            value={draft.maximumPeriod}
            placeholder="Automatic"
            error={errors.maximumPeriod}
            onChange={(value) => updateDraft("maximumPeriod", value)}
          />
        </fieldset>
        {draft.method === "bls" ? (
          <TextSetting
            name="durations"
            label="BLS Trial Transit Durations (days)"
            value={draft.durations}
            error={errors.durations}
            help="Comma-separated durations in days."
            onChange={(value) => updateDraft("durations", value)}
          />
        ) : null}
        <fieldset className="grid gap-3">
          <legend className="mb-2">Preprocessing</legend>
          <label className="flex items-center gap-2">
            <input
              name="flatten"
              type="checkbox"
              checked={draft.flatten}
              className="accent-primary"
              onChange={(event) => updateDraft("flatten", event.target.checked)}
            />
            Flatten Before Search and Folding
          </label>
          {draft.flatten ? (
            <NumericSetting
              name="windowLength"
              label="Flatten Window (cadences)"
              value={draft.windowLength}
              min={3}
              max={1001}
              step={2}
              error={errors.windowLength}
              onChange={(value) => updateDraft("windowLength", value)}
            />
          ) : null}
          <label className="flex items-center gap-2">
            <input
              name="quality"
              type="checkbox"
              checked={draft.hideFlagged}
              className="accent-primary"
              onChange={(event) => updateDraft("hideFlagged", event.target.checked)}
            />
            Exclude Flagged Source Cadences
          </label>
        </fieldset>
        <details className="text-sm">
          <summary className="cursor-pointer outline-ring focus-visible:outline-2">
            Advanced Search and Display
          </summary>
          <div className="grid gap-4 pt-3">
            <NumericSetting
              name="frequencyFactor"
              label="Frequency Factor"
              value={draft.frequencyFactor}
              error={errors.frequencyFactor}
              help="Smaller values test more periods. Switching methods resets the factor: BLS 10; Lomb–Scargle 1."
              onChange={(value) => updateDraft("frequencyFactor", value)}
            />
            <label className="grid gap-1.5">
              Periodogram Chart Type
              <select
                name="periodogramMode"
                aria-label="Periodogram Chart Type"
                className={inputClass}
                value={draft.periodogramMode}
                onChange={(event) =>
                  updateDraft("periodogramMode", event.target.value as AnalysisChartMode)
                }
              >
                <option value="line">Line</option>
                <option value="scatter">Scatter</option>
              </select>
            </label>
            <p className="text-xs text-muted-foreground">
              {draft.method === "bls"
                ? "BLS uses 10 phase bins per shortest trial duration with log-likelihood power."
                : "Lomb–Scargle uses equal weights and floating-mean sinusoids with amplitude in flux units."}{" "}
              Searches are limited to 75,000 trial periods and 250 million sample/trial pairs.
              Narrow the range or increase the frequency factor if a search is too large.
            </p>
          </div>
        </details>
        {Object.keys(errors).length ? (
          <p role="alert" className="text-xs text-destructive">
            Review the highlighted settings before applying.
          </p>
        ) : null}
      </div>
      <DialogFooter className="mt-4">
        <Button type="button" variant="outline" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit">Apply Settings</Button>
      </DialogFooter>
    </form>
  );
}

interface TextSettingProps {
  name: PeriodogramSettingsField;
  label: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  help?: string;
  placeholder?: string;
}

function TextSetting({
  name,
  label,
  value,
  onChange,
  error,
  help,
  placeholder,
  type = "text",
  min,
  max,
  step,
}: TextSettingProps & {
  type?: "text" | "number";
  min?: number;
  max?: number;
  step?: number | "any";
}) {
  const inputId = useId();
  const helpId = `${inputId}-help`;
  const errorId = `${inputId}-error`;
  return (
    <div className="grid min-w-0 gap-1.5">
      <label htmlFor={inputId}>{label}</label>
      <input
        id={inputId}
        name={name}
        type={type}
        className={inputClass}
        value={value}
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        aria-invalid={Boolean(error)}
        aria-describedby={
          [help ? helpId : "", error ? errorId : ""].filter(Boolean).join(" ") || undefined
        }
        onChange={(event) => onChange(event.target.value)}
      />
      {help ? (
        <p id={helpId} className="text-xs text-muted-foreground">
          {help}
        </p>
      ) : null}
      {error ? (
        <p id={errorId} className="text-xs text-destructive">
          {error}
        </p>
      ) : null}
    </div>
  );
}

function NumericSetting(
  props: TextSettingProps & { min?: number; max?: number; step?: number | "any" },
) {
  return <TextSetting min={0} step="any" {...props} type="number" />;
}
