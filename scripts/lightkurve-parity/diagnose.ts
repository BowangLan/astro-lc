// Expose intermediate values for independent Python/TypeScript stage comparisons.
import { openFits } from "../../apps/web/src/features/studio/model/fits-file";
import { extractObservation } from "../../apps/web/src/features/studio/model/fits";
import { extractSapLightCurve } from "../../apps/web/src/lib/photometry/sap/sap-photometry";
import { extractPldFlux } from "../../apps/web/src/lib/correctors/pldcorrector/pldcorrector";
import { correctSffLightCurve } from "../../apps/web/src/lib/correctors/sffcorrector/sffcorrector";
import { decodeNumber } from "./exact-comparison";
import type { JsonNumber } from "./exact-comparison";

const path = process.argv[2];
const inputs = await Bun.file(path).json();
const results = [];
const typed = (values: JsonNumber[]) => Float64Array.from(values, decodeNumber);
for (const item of inputs) {
  const observation = extractObservation(await openFits(Bun.file(item.path)))!;
  let sap;
  let pld;
  if (observation.pixelFrames) {
    const result = extractSapLightCurve(observation);
    sap = {
      flux: [...result.flux],
      fluxError: [...result.fluxError],
      centroidCol: [...result.centroidCol],
      centroidRow: [...result.centroidRow],
      aperturePixels: result.diagnostics.aperturePixels,
    };
    const correction = extractPldFlux(observation, undefined, { random_seed: 42 });
    pld = {
      order: correction.diagnostics.order,
      components: correction.diagnostics.components,
      aperturePixels: correction.diagnostics.aperturePixels,
      pldPixels: correction.diagnostics.pldPixels,
      backgroundPixels: correction.diagnostics.backgroundPixels,
    };
  }
  let isolatedSff;
  try {
    isolatedSff = {
      flux: [
        ...correctSffLightCurve(
          {
            time: typed(item.time),
            flux: typed(item.flux),
            fluxError: typed(item.fluxError),
            centroidCol: typed(item.centroidCol),
            centroidRow: typed(item.centroidRow),
            unit: item.unit,
            mission: item.mission,
          },
          { random_seed: 42 },
        ).flux,
      ],
    };
  } catch (error) {
    isolatedSff = { error: String(error) };
  }
  results.push({ id: item.id, sap, pld, isolatedSff });
}
await Bun.write(
  path + ".actual.json",
  JSON.stringify(results, (_, v) => (typeof v === "number" && !Number.isFinite(v) ? "NaN" : v), 2) +
    "\n",
);
