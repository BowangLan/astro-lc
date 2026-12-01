import { useEffect, useState } from "react";
import type { FoldedFluxRequest, FoldedFluxResult } from "../computation/folded-flux-computation";
import type { FoldedFluxResponse } from "../workers/folded-flux.worker";
import { useStudioDebugFold } from "./use-studio-debug-record";

/** A superseded request terminates its worker; an old curve is never displayed as the new fold. */
export function useFoldedFlux(request: FoldedFluxRequest | null) {
  const [snapshot, setSnapshot] = useState<{
    request: FoldedFluxRequest;
    result?: FoldedFluxResult;
    error?: string;
  } | null>(null);
  useEffect(() => {
    if (!request) return;
    let worker: Worker | undefined;
    let current = true;
    void Promise.resolve()
      .then(() => {
        if (!current) return;
        worker = new Worker(new URL("../workers/folded-flux.worker.ts", import.meta.url), {
          type: "module",
        });
        worker.onmessage = ({ data }: MessageEvent<FoldedFluxResponse>) => {
          if (current) setSnapshot({ request, ...data });
        };
        worker.onerror = (event) => {
          if (current) setSnapshot({ request, error: event.message || "Folding worker failed." });
        };
        worker.onmessageerror = () => {
          if (current)
            setSnapshot({ request, error: "Could not read the folding worker response." });
        };
        worker.postMessage(request);
      })
      .catch((cause: unknown) => {
        if (current)
          setSnapshot({ request, error: cause instanceof Error ? cause.message : String(cause) });
      });
    return () => {
      current = false;
      worker?.terminate();
    };
  }, [request]);
  const active = snapshot?.request === request ? snapshot : null;
  useStudioDebugFold({
    request,
    result: active?.result ?? null,
    error: active?.error ?? null,
    pending: Boolean(request && !active),
  });
  return {
    result: active?.result ?? null,
    error: active?.error ?? null,
    pending: Boolean(request && !active),
  };
}
