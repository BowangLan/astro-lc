import type { FitsObservation } from "../model/fits";

type FitsWorkerResponse = { observation: FitsObservation | null } | { error: string };

export function loadFits(file: File, signal: AbortSignal): Promise<FitsObservation | null> {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./fits.worker.ts", import.meta.url), { type: "module" });

    function finish() {
      signal.removeEventListener("abort", abort);
      worker.terminate();
    }

    function abort() {
      finish();
      reject(signal.reason);
    }

    worker.onmessage = ({ data }: MessageEvent<FitsWorkerResponse>) => {
      finish();
      if ("error" in data) reject(new Error(data.error));
      else resolve(data.observation);
    };
    worker.onerror = () => {
      finish();
      reject(new Error("The browser could not process this FITS file."));
    };
    signal.addEventListener("abort", abort, { once: true });
    worker.postMessage(file);
  });
}
