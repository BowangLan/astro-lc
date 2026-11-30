import type { AstroExecutionProvenance } from "../../../lib/astro/engine/astro-engine-types";
import type { LightCurveData } from "../../../lib/lightcurve/light-curve-data";
import type { FitsObservation } from "../model/fits";

export type PldWorkerRequest =
  | { type: "initialize"; observation: FitsObservation }
  | { type: "extract"; id: number; key: string; pixels: readonly number[] };

export type PldWorkerResponse =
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
    }
  | { type: "error"; id: number; key: string; message: string };

/** Apertures are sets; pixel order and repeated indices must not trigger another fit. */
export function apertureKey(pixels: readonly number[]) {
  return [...new Set(pixels)].sort((a, b) => a - b).join(",");
}
