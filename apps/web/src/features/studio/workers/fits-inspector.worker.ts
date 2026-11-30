import { openFits } from "../model/fits-file";
import type { FitsFile } from "../model/fits-file";
import { describeFits, previewFits } from "../model/fits-inspection";
import type { InspectorRequest, InspectorResponse } from "../model/fits-inspection";

let file: FitsFile | undefined;
function send(response: InspectorResponse, transfer: Transferable[] = []) {
  self.postMessage(response, { transfer });
}

self.onmessage = async ({ data }: MessageEvent<InspectorRequest>) => {
  try {
    if (data.type === "open") {
      file = await openFits(data.file);
      send({ type: "manifest", manifest: describeFits(file) });
      return;
    }
    if (!file) throw new Error("The FITS file is unavailable.");
    const preview = previewFits(file, data.request);
    send(
      { type: "preview", key: data.key, request: data.request, preview },
      preview.kind === "bytes" ? [preview.bytes.buffer] : [],
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : "Could not inspect the FITS file.";
    if (data.type === "open") send({ type: "open-error", message });
    else send({ type: "preview-error", key: data.key, message });
  }
};
