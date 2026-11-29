import { X } from "lucide-react";

export function CadenceReadout({
  time,
  index,
  showIndex = false,
  onClear,
  idleLabel = "Median frame",
}: {
  time: number | undefined;
  index?: number | null;
  showIndex?: boolean;
  onClear?: () => void;
  idleLabel?: string;
}) {
  return (
    <span className="inline-flex min-w-0 items-center gap-1 rounded-full border bg-muted px-2 py-0.5 font-mono text-xs text-muted-foreground tabular-nums">
      <span className="truncate">
        {time === undefined ? (
          idleLabel
        ) : (
          <>
            t = {time}
            {showIndex && index != null ? ` · index ${index}` : null}
          </>
        )}
      </span>
      {onClear && time !== undefined ? (
        <button
          type="button"
          aria-label="Clear Time Selection"
          title="Clear Time Selection"
          className="shrink-0 rounded-sm hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring"
          onClick={onClear}
        >
          <X aria-hidden="true" className="size-3" />
        </button>
      ) : null}
    </span>
  );
}
