import { useId } from "react";
import type { ReactNode } from "react";

export function StudioWindow({
  label,
  count,
  titleAccessory,
  actions,
  children,
}: {
  label: string;
  count?: number;
  titleAccessory?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
}) {
  const labelId = useId();
  return (
    <section
      aria-labelledby={labelId}
      className="flex min-h-0 min-w-0 flex-col rounded-xl border bg-card"
    >
      <header className="flex shrink-0 items-center justify-between gap-3 border-b px-3 py-2 text-xs text-muted-foreground">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <h2 id={labelId} className="shrink-0 font-medium">
            {label}
          </h2>
          {titleAccessory}
        </div>
        {count !== undefined ? <span className="tabular-nums">{count}</span> : null}
        {actions}
      </header>
      {children}
    </section>
  );
}
