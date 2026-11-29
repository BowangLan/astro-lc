import { applyDefaultPld, extractObservation } from "./fits";
import { openFits } from "./fits-file";

self.onmessage = async ({ data }: MessageEvent<Blob>) => {
  try {
    const file = await openFits(data);
    const decoded = extractObservation(file);
    if (!decoded) {
      self.postMessage({ observation: null });
      return;
    }
    const observation = applyDefaultPld(decoded);
    const transfers = new Set([
      observation.time.buffer,
      ...observation.series.map(({ flux }) => flux.buffer),
      ...observation.series.flatMap(({ fluxError }) => (fluxError ? [fluxError.buffer] : [])),
    ]);
    if (observation.quality) transfers.add(observation.quality.flags.buffer);
    if (observation.pixelFrames) {
      const { values, errors, cadenceRows, median } = observation.pixelFrames;
      transfers.add(values.buffer);
      if (errors) transfers.add(errors.buffer);
      transfers.add(cadenceRows.buffer);
      transfers.add(median.buffer);
    }
    self.postMessage({ observation }, { transfer: [...transfers] });
  } catch (error) {
    self.postMessage({
      error: error instanceof Error ? error.message : "Could not read the FITS file.",
    });
  }
};
