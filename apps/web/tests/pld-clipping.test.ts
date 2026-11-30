import { expect, test } from "bun:test";
import reference from "./fixtures/pld-clipping-reference.json";
import { extractPldFlux } from "../src/lib/correctors/pldcorrector/pldcorrector";
import { sigmaClip } from "../src/lib/correctors/pldcorrector/pld-numerics";

function pixelArray(encoded: string): Float32Array {
  const bytes = Buffer.from(encoded, "base64");
  return new Float32Array(
    bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
  );
}

test("PLD retains native iterative-clipping statistics after refitting the 16-knot spline", () => {
  const result = extractPldFlux(
    {
      mission: reference.mission,
      time: Float64Array.from(reference.time),
      pixelFrames: {
        width: reference.width,
        height: reference.height,
        values: pixelArray(reference.valuesBase64),
        errors: pixelArray(reference.errorsBase64),
        pipelineMask: reference.pipelineMask,
        cadenceRows: Uint32Array.from(reference.time, (_, i) => i),
      },
    },
    undefined,
    reference.options,
  );
  const clipped = result.diagnostics.fitMask.flatMap((selected, i) => (selected ? [] : [i]));
  expect(clipped).toEqual(reference.clippedIndices);
  expect(result.diagnostics.fitMask[0]).toBe(true);
  // Regression of the 251.96 e-/s algorithm bug; the full matrix still requires
  // exact array equality and reports remaining backend floating-point differences.
  expect(
    Math.max(...result.flux.map((value, i) => Math.abs(value - reference.flux[i]))),
  ).toBeLessThan(1e-5);
  // Native RegressionCorrector squares float32 source errors before promotion
  // for addition of model variance, even with uncertainty propagation disabled.
  expect(Array.from(result.fluxError)).toEqual(reference.fluxError);
  expect(reference.maskPropagation.quantityHasMask).toBe(false);
  expect(reference.maskPropagation.quantityValues).toEqual([1, 99, 4]);
});

test("the generic sigmaClip API continues to honor an explicitly masked sample", () => {
  const values = Float64Array.from([0, 0, 0, 0, 0, 100]);
  expect(sigmaClip(values, [true, true, true, true, true, false], 5)).toEqual([
    false,
    false,
    false,
    false,
    false,
    true,
  ]);
});
