import type { FitsObservation } from "./fits";
import type { ActiveLayerConfig } from "./light-curve-layer";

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
      warnings?: readonly string[];
      aperturePixels?: readonly number[];
    }
  | { type: "error"; id: number; key: string; message: string };
