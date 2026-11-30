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
      warnings?: readonly string[];
    }
  | { type: "error"; id: number; key: string; message: string };

/** Apertures are sets; pixel order and repeated indices must not trigger another fit. */
export function apertureKey(pixels: readonly number[]) {
  return [...new Set(pixels)].sort((a, b) => a - b).join(",");
}
