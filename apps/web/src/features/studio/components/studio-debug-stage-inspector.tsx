import { useState } from "react";
import { Button } from "@/components/ui/button";
import { debugRows, debugStages, numericSummary } from "../model/studio-debug-data";
import type { DebugReading, DebugStageName } from "../model/studio-debug-data";

/** Bounded samples keep browser/LLM inspection useful without printing entire observations. */
export function StudioDebugStageInspector({ reading }: { reading: DebugReading }) {
  const stages = debugStages(reading);
  const [selected, setSelected] = useState<DebugStageName>("binned");
  const [offset, setOffset] = useState(0);
  const name = stages[selected] ? selected : (Object.keys(stages)[0] as DebugStageName | undefined);
  const stage = name ? stages[name] : null;
  if (!name || !stage) return <p>No current stage data yet.</p>;
  const count = stage.columns.time.length;
  const start = Math.min(offset, Math.max(0, count - 1));
  return (
    <div className="mt-3 space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <label>
          Stage{" "}
          <select
            aria-label="Debug data stage"
            className="rounded border bg-background p-1"
            value={name}
            onChange={(event) => {
              setSelected(event.target.value as DebugStageName);
              setOffset(0);
            }}
          >
            {Object.keys(stages).map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <Button
          size="xs"
          variant="outline"
          disabled={start === 0}
          onClick={() => setOffset(Math.max(0, start - 20))}
        >
          Previous rows
        </Button>
        <Button
          size="xs"
          variant="outline"
          disabled={start + 20 >= count}
          onClick={() => setOffset(start + 20)}
        >
          Next rows
        </Button>
        <span>
          Rows {count ? start + 1 : 0}–{Math.min(count, start + 20)} of {count.toLocaleString()}
        </span>
      </div>
      <p className="font-mono break-all">{stage.sourcePath}</p>
      <div className="overflow-x-auto">
        <table className="w-full text-left tabular-nums">
          <thead>
            <tr>
              <th>Column</th>
              <th>Finite</th>
              <th>Nonfinite</th>
              <th>Minimum</th>
              <th>Median</th>
              <th>Maximum</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(stage.columns).map(([key, values]) => {
              const s = numericSummary(values);
              return (
                <tr key={key}>
                  <td className="pr-3 font-mono">{key}</td>
                  <td>{s.finite}</td>
                  <td>{s.nonfinite}</td>
                  <td>{s.min?.toPrecision(9) ?? "—"}</td>
                  <td>{s.median?.toPrecision(9) ?? "—"}</td>
                  <td>{s.max?.toPrecision(9) ?? "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <pre
        className="max-h-64 overflow-auto rounded bg-muted p-2 text-[11px]"
        data-testid="debug-stage-rows"
      >
        {JSON.stringify(debugRows(reading, name, start, 20), null, 2)}
      </pre>
    </div>
  );
}
