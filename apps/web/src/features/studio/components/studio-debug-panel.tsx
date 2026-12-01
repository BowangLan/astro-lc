import {
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { Button } from "@/components/ui/button";
import fixtureUrl from "../../../../tests/fixtures/pi-mensae-sector1-lc.fits.gz?url";
import referenceUrl from "../../../../tests/fixtures/pi-mensae-sector1-reference.json?url";
import { usePeriodAnalysis } from "../hooks/use-period-analysis";
import { useStudioStoreInstance } from "../state/studio-store-context";
import { StudioDebugContext } from "../state/studio-debug-context";
import { defaultPeriodAnalysis } from "../model/period-analysis";
import { piMensaeTutorialSettings } from "../model/folded-flux-settings";
import {
  compareDebugReference,
  debugRows,
  debugChartRows,
  debugSnapshot,
  debugStages,
  debugStatus,
  fingerprintDebugFile,
} from "../model/studio-debug-data";
import type { DebugFileIdentity, DebugReference } from "../model/studio-debug-data";
import type { StudioDebugApi } from "../model/studio-debug-api";
import { StudioDebugStageInspector } from "./studio-debug-stage-inspector";

export function StudioDebugPanel() {
  const observedStore = useContext(StudioDebugContext)!;
  const observed = useSyncExternalStore(observedStore.subscribe, observedStore.getSnapshot);
  const store = useStudioStoreInstance();
  const { dataset, snapshot: analysis } = usePeriodAnalysis();
  const [reference, setReference] = useState<DebugReference | null>(null);
  const [identity, setIdentity] = useState<{ file: File; value: DebugFileIdentity } | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const file = dataset?.file;

  useEffect(() => {
    const controller = new AbortController();
    void fetch(referenceUrl, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`Reference fetch failed (${response.status}).`);
        return response.json() as Promise<DebugReference>;
      })
      .then(setReference)
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setLoadError(String(cause));
      });
    return () => controller.abort();
  }, []);
  useEffect(() => {
    if (!file) return;
    let current = true;
    void fingerprintDebugFile(file)
      .then((value) => {
        if (current) setIdentity({ file, value });
      })
      .catch((cause: unknown) => {
        if (current) setLoadError(String(cause));
      });
    return () => {
      current = false;
    };
  }, [file]);

  const reading = useMemo(
    () => ({
      store,
      observed,
      analysis,
      reference,
      file: identity && file === identity.file ? identity.value : null,
      loadError,
    }),
    [store, observed, analysis, reference, file, identity, loadError],
  );
  const readingRef = useRef(reading);
  useEffect(() => {
    readingRef.current = reading;
  }, [reading]);
  useEffect(() => {
    const api = Object.freeze<StudioDebugApi>({
      schemaVersion: 1,
      status: () => debugStatus(readingRef.current),
      snapshot: (options?: { arrays?: boolean }) =>
        debugSnapshot(readingRef.current, options?.arrays),
      rows: (stage, options) =>
        debugRows(readingRef.current, stage, options?.offset, options?.limit),
      chart: (title, options) =>
        debugChartRows(readingRef.current, title, options?.offset, options?.limit),
      compareReference: () => compareDebugReference(readingRef.current),
    });
    window.__ASTRO_DEBUG__ = api;
    return () => {
      if (window.__ASTRO_DEBUG__ === api) delete window.__ASTRO_DEBUG__;
    };
  }, []);

  const loadFixture = useCallback(
    async (recipe: string, signal: AbortSignal) => {
      setLoading(true);
      setLoadError(null);
      try {
        if (recipe !== "tutorial" && recipe !== "original")
          throw new Error(`Unknown debug recipe: ${recipe}. Use tutorial or original.`);
        const response = await fetch(fixtureUrl, { signal });
        if (!response.ok) throw new Error(`Fixture fetch failed (${response.status}).`);
        const bytes = await response.arrayBuffer();
        const header = new Uint8Array(bytes, 0, Math.min(2, bytes.byteLength));
        const fits = new File(
          [bytes],
          header[0] === 0x1f && header[1] === 0x8b
            ? "pi-mensae-sector1-lc.fits.gz"
            : "pi-mensae-sector1-lc.fits",
        );
        await store.actions.addDataset(fits, null, signal);
        const current = store.getSnapshot();
        const dataset = current.datasets.find((entry) => entry.id === current.activeId)!;
        const pdc = dataset.observation?.series.find((series) => /PDC/i.test(series.name));
        if (!pdc) throw new Error("The fixture has no PDC flux layer.");
        const sourceId = `source:${pdc.name}`;
        store.actions.activateLayer(sourceId);
        // Comparisons should not obscure which source was reproduced.
        for (const layer of store.getLayerSnapshot(dataset.id).layers)
          if (layer.visible && layer.id !== sourceId) store.actions.toggleLayer(layer.id);
        if (recipe === "original") {
          store.actions.toggleOutliers(sourceId);
          store.actions.configureAnalysis({ hideFlagged: true });
          store.actions.configureAnalysis({ customPeriod: 6.27 });
        } else
          store.actions.configureFoldedAnalysis(piMensaeTutorialSettings(defaultPeriodAnalysis));
      } catch (cause) {
        if (!signal.aborted) setLoadError(cause instanceof Error ? cause.message : String(cause));
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    },
    [store],
  );
  useEffect(() => {
    const query = new URLSearchParams(location.search);
    if (query.get("debug") !== "pi-mensae") return;
    const controller = new AbortController();
    // Defer so StrictMode's discarded mount cannot start an extra FITS worker.
    void Promise.resolve().then(() => {
      if (!controller.signal.aborted)
        return loadFixture(query.get("recipe") ?? "tutorial", controller.signal);
    });
    return () => controller.abort();
  }, [loadFixture]);

  const status = debugStatus(reading);
  const comparison = compareDebugReference(reading);
  const stages = debugStages(reading);
  function downloadReport() {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(debugSnapshot(reading, true), null, 2)], {
        type: "application/json",
      }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "astro-debug-report.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <aside
      aria-label="Studio data debugger"
      className="m-3 mb-0 rounded-lg border border-amber-500/40 bg-card p-3 text-xs"
    >
      <div className="flex flex-wrap items-center gap-2">
        <strong>Data debugger · development only</strong>
        <span role="status" data-testid="debug-status">
          {loading ? "Loading fixture…" : `${status.state}: ${status.message}`}
        </span>
        <Button
          size="xs"
          variant="outline"
          disabled={loading}
          onClick={() => {
            void loadFixture("tutorial", new AbortController().signal);
          }}
        >
          Load Pi Mensae tutorial
        </Button>
        <Button size="xs" variant="outline" disabled={!dataset} onClick={downloadReport}>
          Export debug report
        </Button>
        <span data-testid="debug-reference">Native reference: {comparison.status}</span>
      </div>
      {loadError ? (
        <p role="alert" className="mt-2 text-destructive">
          {loadError}
        </p>
      ) : null}
      <details className="mt-2" onToggle={(event) => setExpanded(event.currentTarget.open)}>
        <summary className="cursor-pointer">Inspect stages and console API</summary>
        <p className="my-2">
          Read-only DevTools API: <code>window.__ASTRO_DEBUG__.snapshot()</code>,{" "}
          <code>.rows("binned", {"{ offset: 0, limit: 20 }"})</code>,{" "}
          <code>.compareReference()</code>. Export includes full arrays, original FITS SHA256, saved
          settings, cadence lineage, and the actual filtered/drawn chart points.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-left">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Rows</th>
                <th>Actual source property</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(stages).map(([name, stage]) => (
                <tr key={name}>
                  <td className="pr-4 py-1 font-mono">{name}</td>
                  <td className="pr-4 tabular-nums">
                    {stage.columns.time.length.toLocaleString()}
                  </td>
                  <td className="font-mono">{stage.sourcePath}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {expanded ? <StudioDebugStageInspector reading={reading} /> : null}
      </details>
    </aside>
  );
}
