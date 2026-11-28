import { useId } from "react";
import type { ReactNode } from "react";

export function StudioWindow({
  label,
  count,
  children,
}: {
  label: string;
  count?: number;
  children?: ReactNode;
}) {
  const labelId = useId();
  return (
    <section
      aria-labelledby={labelId}
      className="flex min-h-0 min-w-0 flex-col rounded-xl border bg-card"
    >
      <header className="flex shrink-0 items-center justify-between gap-3 border-b px-3 py-2 text-xs text-muted-foreground">
        <h2 id={labelId} className="font-medium">
          {label}
        </h2>
        {count !== undefined ? <span className="tabular-nums">{count}</span> : null}
      </header>
      {children}
    </section>
  );
}
