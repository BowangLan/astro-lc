import { extractObservation } from "../model/fits";
import { applyDefaultPld } from "../computation/default-light-curve";
import { createStudioAstroEngine } from "./studio-astro-engine";
import { curveTransferBuffers } from "./curve-transfers";

const engine = createStudioAstroEngine();
import { openFits } from "../model/fits-file";

self.onmessage = async ({ data }: MessageEvent<Blob>) => {
  try {
    const file = await openFits(data);
    const decoded = extractObservation(file);
    if (!decoded) {
      self.postMessage({ observation: null });
      return;
    }
    const observation = await applyDefaultPld(engine, decoded);
    const filename = data instanceof File ? data.name : null;
    if (filename) {
      observation.filename = filename;
      if (observation.metadata && filename.toLowerCase().includes("fast")) {
        observation.metadata.fastCadence = true;
      }
    }
    const transfers = new Set([
      observation.time.buffer,
      ...observation.series.map(({ flux }) => flux.buffer),
      ...observation.series.flatMap(({ fluxError }) => (fluxError ? [fluxError.buffer] : [])),
    ]);
    for (const series of observation.series) {
      if (series.processing?.curve) {
        for (const buffer of curveTransferBuffers(series.processing.curve)) transfers.add(buffer);
      }
    }
    if (observation.quality) transfers.add(observation.quality.flags.buffer);
    if (observation.cadenceno) transfers.add(observation.cadenceno.buffer);
    if (observation.centroids) {
      transfers.add(observation.centroids.col.buffer);
      transfers.add(observation.centroids.row.buffer);
    }
    if (observation.pixelFrames) {
      const { values, errors, background, posCorr1, posCorr2, cadenceRows, median } =
        observation.pixelFrames;
      transfers.add(values.buffer);
      if (errors) transfers.add(errors.buffer);
      if (background) transfers.add(background.buffer);
      if (posCorr1) transfers.add(posCorr1.buffer);
      if (posCorr2) transfers.add(posCorr2.buffer);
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
