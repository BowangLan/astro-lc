import { analyzeFits } from "./fits";

self.onmessage = async ({ data }: MessageEvent<Blob>) => {
  try {
    const observation = await analyzeFits(data);
    const transfers = [
      observation.time.buffer,
      ...observation.series.map(({ flux }) => flux.buffer),
    ];
    if (observation.quality) transfers.push(observation.quality.flags.buffer);
    self.postMessage({ observation }, { transfer: transfers });
  } catch (error) {
    self.postMessage({
      error: error instanceof Error ? error.message : "Could not read the FITS file.",
    });
  }
};
