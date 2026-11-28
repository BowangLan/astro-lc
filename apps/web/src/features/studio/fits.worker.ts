import { extractObservation } from "./fits";
import { openFits } from "./fits-file";

self.onmessage = async ({ data }: MessageEvent<Blob>) => {
  try {
    const file = await openFits(data);
    const observation = extractObservation(file);
    if (!observation) {
      self.postMessage({ observation });
      return;
    }
    const transfers = [
      observation.time.buffer,
      ...observation.series.map(({ flux }) => flux.buffer),
    ];
    if (observation.quality) transfers.push(observation.quality.flags.buffer);
    if (observation.pixelFrames) {
      const { values, cadenceRows, median } = observation.pixelFrames;
      transfers.push(values.buffer, cadenceRows.buffer, median.buffer);
    }
    self.postMessage({ observation }, { transfer: transfers });
  } catch (error) {
    self.postMessage({
      error: error instanceof Error ? error.message : "Could not read the FITS file.",
    });
  }
};
