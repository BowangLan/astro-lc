import type { LightCurveData } from "../../../lib/lightcurve/light-curve-data";

/** Engine results own their arrays; transfer only ArrayBuffers, never shared memory. */
export function curveTransferBuffers(curve: LightCurveData): ArrayBuffer[] {
  const buffers = [curve.time.buffer, curve.flux.buffer, curve.sourceIndices.buffer];
  if (curve.fluxError) buffers.push(curve.fluxError.buffer);
  return [...new Set(buffers)].filter(
    (buffer): buffer is ArrayBuffer => buffer instanceof ArrayBuffer,
  );
}
