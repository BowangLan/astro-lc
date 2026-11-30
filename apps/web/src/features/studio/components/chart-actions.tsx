import { ChevronDown, Filter, Table2, X } from "lucide-react";
import { Popover } from "radix-ui";
import { useId, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { emptyChartFilters, hasAxisFilter, parseAxisFilter } from "../model/chart-data";
import type { ChartData, ChartFilters, ChartAxisFilter } from "../model/chart-data";
import { ChartDataTable } from "./chart-data-table";

export function ChartActions({
  title,
  description,
  data,
  filters,
  onFiltersChange,
  matchingRows,
}: {
  title: string;
  description?: string;
  data: ChartData;
  filters: ChartFilters;
  onFiltersChange: (filters: ChartFilters) => void;
  matchingRows: readonly number[] | null;
}) {
  const [open, setOpen] = useState(false);
  const active = Number(hasAxisFilter(filters.x)) + Number(hasAxisFilter(filters.y));
  return (
    <div
      role="group"
      aria-label={`${title} data actions`}
      className="@container/chart-actions flex min-w-0 shrink-0 flex-wrap items-center gap-1.5"
    >
      {(["x", "y"] as const).map((axis) =>
        hasAxisFilter(filters[axis]) ? (
          <Button
            key={axis}
            type="button"
            size="xs"
            variant="outline"
            className="max-w-full rounded-full border-sky-500/35 bg-sky-500/10 text-sky-700 hover:bg-sky-500/20 dark:text-sky-300"
            aria-label={`Remove ${axis.toUpperCase()} filter for ${title}`}
            title={`${data[axis].label}: ${filterLabel(filters[axis])} · Remove filter`}
            onClick={() => onFiltersChange({ ...filters, [axis]: {} })}
          >
            <span className="truncate">
              {axis.toUpperCase()}: {filterLabel(filters[axis])}
            </span>
            <X aria-hidden="true" />
          </Button>
        ) : null,
      )}
      <div className="ml-auto flex items-center gap-1">
        <Dialog>
          <DialogTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              aria-label={`View raw data for ${title}`}
              title="View raw data"
            >
              <Table2 aria-hidden="true" />
              <span className="hidden @min-[15rem]/chart-actions:inline">Raw Data</span>
            </Button>
          </DialogTrigger>
          <DialogContent className="flex h-[min(52rem,calc(100dvh-2rem))] w-[calc(100vw-2rem)] min-w-0 max-w-none flex-col gap-0 overflow-hidden p-0 sm:w-[calc(100vw-3rem)] sm:max-w-none">
            <header className="min-w-0 shrink-0 space-y-1 border-b px-4 py-3 pr-12">
              <DialogTitle className="text-sm leading-5">{title} · Raw Data</DialogTitle>
              {description ? (
                <p className="text-xs leading-5 wrap-anywhere text-muted-foreground">
                  {description}
                </p>
              ) : null}
              <DialogDescription className="max-w-[80ch] text-xs leading-5 text-pretty">
                Full-resolution inputs to this view, before X/Y filters and drawing simplification.
                Existing layer processing and quality settings are included.
              </DialogDescription>
            </header>
            <ChartDataTable data={data} matchingRows={matchingRows} />
          </DialogContent>
        </Dialog>
        <Popover.Root open={open} onOpenChange={setOpen}>
          <Popover.Trigger asChild>
            <Button
              type="button"
              variant="outline"
              size="xs"
              aria-label={`X and Y filters for ${title}`}
              title="X and Y filters"
              className={
                active
                  ? "border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-300"
                  : undefined
              }
            >
              <Filter aria-hidden="true" />
              <span className="hidden @min-[15rem]/chart-actions:inline">
                Filters{active ? ` (${active})` : ""}
              </span>
              <ChevronDown aria-hidden="true" />
            </Button>
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Content
              align="end"
              sideOffset={6}
              aria-label={`${title} axis filters`}
              className="z-50 w-80 max-w-[calc(100vw-2rem)] rounded-xl border bg-popover p-3 text-popover-foreground shadow-md outline-none"
            >
              <AxisFilterForm
                data={data}
                filters={filters}
                onApply={(next) => {
                  onFiltersChange(next);
                  setOpen(false);
                }}
              />
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
      </div>
    </div>
  );
}

function filterLabel({ min, max }: ChartAxisFilter) {
  if (min !== undefined && max !== undefined) return `${min} – ${max}`;
  return min !== undefined ? `≥ ${min}` : `≤ ${max}`;
}

function AxisFilterForm({
  data,
  filters,
  onApply,
}: {
  data: ChartData;
  filters: ChartFilters;
  onApply: (filters: ChartFilters) => void;
}) {
  const id = useId();
  const [draft, setDraft] = useState(() => ({
    x: { min: filters.x.min?.toString() ?? "", max: filters.x.max?.toString() ?? "" },
    y: { min: filters.y.min?.toString() ?? "", max: filters.y.max?.toString() ?? "" },
  }));
  const [error, setError] = useState<string | null>(null);
  return (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault();
        const x = parseAxisFilter(draft.x.min, draft.x.max);
        const y = parseAxisFilter(draft.y.min, draft.y.max);
        if (typeof x === "string" || typeof y === "string") {
          setError(typeof x === "string" ? `X: ${x}` : `Y: ${y}`);
          return;
        }
        onApply({ x, y });
      }}
    >
      <div className="space-y-1">
        <h3 className="text-xs font-medium">Filter this view</h3>
        <p className="text-xs text-muted-foreground">
          Inclusive bounds. Leave blank for no limit. Source data and analysis stay unchanged.
        </p>
      </div>
      {(["x", "y"] as const).map((axis) => (
        <fieldset key={axis} className="space-y-1.5">
          <legend className="max-w-full truncate text-xs font-medium" title={data[axis].label}>
            {axis.toUpperCase()} · {data[axis].label}
          </legend>
          <div className="grid grid-cols-2 gap-2">
            {(["min", "max"] as const).map((bound) => (
              <label key={bound} className="space-y-1 text-xs text-muted-foreground">
                <span>{bound === "min" ? "Minimum" : "Maximum"}</span>
                <Input
                  type="number"
                  step="any"
                  value={draft[axis][bound]}
                  placeholder="No limit"
                  aria-label={`${axis.toUpperCase()} ${bound === "min" ? "minimum" : "maximum"}`}
                  aria-describedby={error ? `${id}-error` : undefined}
                  onChange={(event) => {
                    setDraft({ ...draft, [axis]: { ...draft[axis], [bound]: event.target.value } });
                    setError(null);
                  }}
                />
              </label>
            ))}
          </div>
        </fieldset>
      ))}
      {error ? (
        <p id={`${id}-error`} role="alert" className="text-xs text-destructive">
          {error}
        </p>
      ) : null}
      <div className="flex items-center justify-between gap-2 border-t pt-3">
        <Button type="button" variant="ghost" size="xs" onClick={() => onApply(emptyChartFilters)}>
          Clear All
        </Button>
        <Button type="submit" size="xs">
          Apply Filters
        </Button>
      </div>
    </form>
  );
}
