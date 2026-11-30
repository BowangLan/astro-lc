import { useState } from "react";
import type { ChartData } from "../model/chart-data";

const number = new Intl.NumberFormat();

/** Scroll through all original rows at full precision, with optional local axis filtering. */
export function ChartDataTable({
  data,
  matchingRows,
}: {
  data: ChartData;
  matchingRows: readonly number[] | null;
}) {
  const [filteredOnly, setFilteredOnly] = useState(false);
  const rows = filteredOnly ? matchingRows : null;
  const count = rows?.length ?? data.rowCount;
  return (
    <>
      <div className="flex min-w-0 shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3 text-xs">
        <span className="text-muted-foreground tabular-nums">
          {number.format(data.rowCount)} total rows ·{" "}
          {number.format(matchingRows?.length ?? data.rowCount)} match X/Y filters
        </span>
        <label className="flex shrink-0 items-center gap-2 whitespace-nowrap">
          <input
            type="checkbox"
            checked={filteredOnly}
            className="accent-primary"
            onChange={(event) => setFilteredOnly(event.target.checked)}
          />
          Matching rows only
        </label>
      </div>
      <div
        className="relative isolate mx-4 mb-3 min-h-0 min-w-0 flex-1 overflow-auto rounded-lg border bg-background outline-ring focus-visible:outline-2 focus-visible:-outline-offset-2"
        tabIndex={0}
        role="region"
        aria-label="Raw chart data"
      >
        <table className="w-full border-separate border-spacing-0 text-xs leading-5 tabular-nums">
          <thead>
            <tr>
              <th
                scope="col"
                className="sticky top-0 z-10 w-1 bg-popover px-3 py-2 text-left font-medium whitespace-nowrap text-muted-foreground shadow-[inset_0_-1px_0_var(--border)]"
              >
                Row (0-based)
              </th>
              {data.columns.map((column) => (
                <th
                  key={column.key}
                  scope="col"
                  className="sticky top-0 z-10 bg-popover px-3 py-2 text-left font-medium whitespace-nowrap text-muted-foreground shadow-[inset_0_-1px_0_var(--border)]"
                >
                  {column.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: count }, (_, offset) => {
              const row = rows?.[offset] ?? offset;
              return (
                <tr key={row} className="even:bg-muted/25 hover:bg-muted/50">
                  <th
                    scope="row"
                    className="border-b px-3 py-1.5 text-left align-middle font-normal whitespace-nowrap text-muted-foreground"
                  >
                    {row}
                  </th>
                  {data.columns.map((column) => (
                    <td
                      key={column.key}
                      className="border-b px-3 py-1.5 text-left align-middle whitespace-nowrap"
                    >
                      {formatCell(column.valueAt(row))}
                    </td>
                  ))}
                </tr>
              );
            })}
            {!count ? (
              <tr>
                <td
                  colSpan={data.columns.length + 1}
                  className="p-10 text-center text-muted-foreground"
                >
                  No rows match these filters. Clear a filter or turn off “Matching rows only”.
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </>
  );
}

function formatCell(value: string | number | null | undefined) {
  if (value == null) return "—";
  return String(value);
}
