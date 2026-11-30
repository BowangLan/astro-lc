import type { AstroExecutionProvenance } from "../../../lib/astro/engine/astro-engine-types";
import type { LightCurveData } from "../../../lib/lightcurve/light-curve-data";
import type { FitsObservation } from "../model/fits";
import type { ActiveLayerConfig } from "../model/light-curve-layer";

export type LayerWorkerRequest =
  | { type: "initialize"; observation: FitsObservation }
  | { type: "extract"; id: number; key: string; config: ActiveLayerConfig };

export type LayerWorkerResponse =
  | {
      type: "result";
      id: number;
      key: string;
      flux: Float64Array;
      fluxError?: Float64Array;
      /** Scientific output before chart alignment; sourceIndices refer to observation cadences. */
      curve?: LightCurveData;
      execution?: readonly AstroExecutionProvenance[];
      warnings?: readonly string[];
      aperturePixels?: readonly number[];
    }
  | { type: "error"; id: number; key: string; message: string };
