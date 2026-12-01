import { useId, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { parseCustomPeriod } from "../model/period-analysis";

/** Local text is a draft; only a valid submission changes the dataset's folding period. */
export function FoldedPeriodControl({
  period,
  custom,
  sourceLabel,
  onApply,
}: {
  period: number;
  custom: boolean;
  sourceLabel: string;
  onApply: (period: number | null) => void;
}) {
  const inputId = useId();
  const errorId = `${inputId}-error`;
  const [draft, setDraft] = useState(() => period.toString());
  const [error, setError] = useState<string | null>(null);
  return (
    <form
      noValidate
      className="min-w-0 space-y-1.5"
      onSubmit={(event) => {
        event.preventDefault();
        const parsed = parseCustomPeriod(draft);
        if (typeof parsed === "string") {
          setError(parsed);
          event.currentTarget.querySelector("input")?.focus();
          return;
        }
        setError(null);
        onApply(parsed);
      }}
    >
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor={inputId} className="shrink-0">
          Period (days)
        </label>
        <Input
          id={inputId}
          name="customPeriod"
          type="number"
          step="any"
          min={0}
          className="h-7 w-36 text-xs tabular-nums md:text-xs"
          value={draft}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? errorId : undefined}
          onChange={(event) => {
            setDraft(event.target.value);
            setError(null);
          }}
        />
        <Button type="submit" size="xs" variant="outline">
          Apply
        </Button>
        <span className="text-muted-foreground">{custom ? "custom" : sourceLabel}</span>
        {custom ? (
          <Button type="button" size="xs" variant="ghost" onClick={() => onApply(null)}>
            Use Periodogram
          </Button>
        ) : null}
      </div>
      {error ? (
        <p id={errorId} role="alert" className="text-xs text-destructive">
          {error}
        </p>
      ) : null}
    </form>
  );
}
