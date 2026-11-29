import { describe, expect, test } from "bun:test";
import {
  centroidQuadratic,
  estimateCentroids,
  estimateCentroidsMoments,
  estimateCentroidsQuadratic,
} from "../src/lib/photometry/sap/sap-centroids";
import {
  computeMedianImage,
  createThresholdMask,
  extractSapLightCurve,
  resolveSapApertureMask,
} from "../src/lib/photometry/sap/sap-photometry";
import type { SapInput, SapPixelFrames } from "../src/lib/photometry/sap/sap-types";

function makeSyntheticTpf(): SapInput {
  const width = 5;
  const height = 5;
  const frameSize = width * height;
  const cadences = 4;
  const values = new Float64Array(cadences * frameSize);
  const errors = new Float64Array(cadences * frameSize);

  const fillGaussian = (
    cadence: number,
    cx: number,
    cy: number,
    amp: number,
    nanPixel?: number,
  ) => {
    const offset = cadence * frameSize;
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < width; col++) {
        const idx = row * width + col;
        const dx = col - cx;
        const dy = row - cy;
        let flux = 10 + amp * Math.exp((-0.5 * (dx * dx + dy * dy)) / (0.8 * 0.8));
        if (row === 0 && col === 0) flux += 400;
        if (idx === nanPixel) {
          values[offset + idx] = NaN;
          errors[offset + idx] = NaN;
        } else {
          values[offset + idx] = flux;
          errors[offset + idx] = Math.sqrt(Math.max(flux, 1));
        }
      }
    }
  };

  fillGaussian(0, 2.25, 1.8, 500);
  fillGaussian(1, 2.1, 2.15, 480, 2 * width + 1);
  // Cadence 2: all-zero flux frame with finite errors
  errors.fill(1.5, 2 * frameSize, 3 * frameSize);
  fillGaussian(3, 2.0, 2.0, 510);

  return {
    time: Float64Array.of(1000.0, 1000.02, 1000.04, 1000.06),
    pixelFrames: {
      width,
      height,
      values,
      errors,
      cadenceRows: Uint32Array.of(0, 1, 2, 3),
      pipelineMask: Array.from({ length: frameSize }, (_, idx) =>
        [7, 11, 12, 13, 17].includes(idx),
      ),
      column: 100,
      row: 200,
    },
  };
}

describe("centroidQuadratic", () => {
  test("matches lightkurve.utils.centroid_quadratic on Gaussian, masked, negative, edge, and degenerate images", () => {
    const width = 5;
    const height = 5;
    const img = new Float64Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        img[y * width + x] =
          100 * Math.exp((-0.5 * ((x - 2.3) ** 2 + (y - 1.7) ** 2)) / (1.2 * 1.2));
      }
    }

    const [cx, cy] = centroidQuadratic(img, width, height);
    expect(cx).toBeCloseTo(2.280349308803113, 12);
    expect(cy).toBeCloseTo(1.7196506911968865, 12);

    // Mask excluding neighbor (row=1, col=3 -> index 8) triggers NaN patch mean fill
    const mask = new Array<boolean>(width * height).fill(true);
    mask[1 * width + 3] = false;
    const [mcx, mcy] = centroidQuadratic(img, width, height, mask);
    expect(mcx).toBeCloseTo(2.2096336841376414, 12);
    expect(mcy).toBeCloseTo(1.7903663158623584, 12);

    // All-negative image (lightkurve#1401)
    const negImg = Float64Array.from(img, (v) => v - 200);
    const [ncx, ncy] = centroidQuadratic(negImg, width, height);
    expect(ncx).toBeCloseTo(2.2803493088031126, 12);
    expect(ncy).toBeCloseTo(1.719650691196887, 12);

    // Peak near corner (0, 0) clamps 3x3 patch center to (1, 1)
    const edgeImg = new Float64Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        edgeImg[y * width + x] =
          100 * Math.exp((-0.5 * ((x - 0.2) ** 2 + (y - 0.1) ** 2)) / (1.5 * 1.5));
      }
    }
    const [ecx, ecy] = centroidQuadratic(edgeImg, width, height);
    expect(ecx).toBeCloseTo(-0.6460041994869146, 12);
    expect(ecy).toBeCloseTo(-0.8741013887816309, 12);

    // Flat image has singular Hessian determinant -> [NaN, NaN]
    const [fx, fy] = centroidQuadratic(new Float64Array(width * height).fill(5), width, height);
    expect(Number.isNaN(fx)).toBe(true);
    expect(Number.isNaN(fy)).toBe(true);

    // Frame smaller than 3x3 -> [NaN, NaN]
    const [sx, sy] = centroidQuadratic(Float64Array.of(1, 2, 3, 4), 2, 2);
    expect(Number.isNaN(sx)).toBe(true);
    expect(Number.isNaN(sy)).toBe(true);

    // Empty mask or all-NaN image -> [NaN, NaN]
    const [ex, ey] = centroidQuadratic(img, width, height, new Array(width * height).fill(false));
    expect(Number.isNaN(ex)).toBe(true);
    expect(Number.isNaN(ey)).toBe(true);
  });
});

describe("extractSapLightCurve flux methods and lightkurve parity", () => {
  test("matches lightkurve reference values for sum, median, mean flux and fluxError", () => {
    const tpf = makeSyntheticTpf();

    const sumRes = extractSapLightCurve(tpf, {
      aperture_mask: "threshold",
      flux_method: "sum",
      centroid_method: "moments",
    });
    expect(sumRes.diagnostics.method).toBe("sap");
    expect(sumRes.diagnostics.resolvedMaskKind).toBe("threshold");
    expect(sumRes.diagnostics.aperturePixels).toEqual([7, 8, 11, 12, 13, 17, 18]);
    expect(sumRes.diagnostics.fluxMethod).toBe("sum");
    expect(sumRes.diagnostics.centroidMethod).toBe("moments");
    expect(sumRes.diagnostics.warnings).toEqual([]);

    expect(sumRes.flux[0]).toBeCloseTo(1730.2021393487432, 10);
    expect(sumRes.flux[1]).toBeCloseTo(1454.4623670263882, 10);
    expect(Number.isNaN(sumRes.flux[2])).toBe(true);
    expect(sumRes.flux[3]).toBeCloseTo(1727.7836729082126, 10);

    expect(sumRes.fluxError[0]).toBeCloseTo(41.59569856786568, 10);
    expect(sumRes.fluxError[1]).toBeCloseTo(38.137414267702894, 10);
    expect(sumRes.fluxError[2]).toBeCloseTo(3.968626966596886, 10);
    expect(sumRes.fluxError[3]).toBeCloseTo(41.5666172896979, 10);

    expect(sumRes.centroidCol[0]).toBeCloseTo(102.28281698719174, 10);
    expect(sumRes.centroidCol[1]).toBeCloseTo(102.35488888016077, 10);
    expect(Number.isNaN(sumRes.centroidCol[2])).toBe(true);
    expect(sumRes.centroidCol[3]).toBeCloseTo(102.13531995848798, 10);

    expect(sumRes.centroidRow[0]).toBeCloseTo(201.86993301262788, 10);
    expect(sumRes.centroidRow[1]).toBeCloseTo(202.10698222489648, 10);
    expect(Number.isNaN(sumRes.centroidRow[2])).toBe(true);
    expect(sumRes.centroidRow[3]).toBeCloseTo(202.0, 10);

    const medRes = extractSapLightCurve(tpf, {
      aperture_mask: "threshold",
      flux_method: "median",
      centroid_method: "quadratic",
    });
    expect(medRes.flux[0]).toBeCloseTo(205.42075918980416, 10);
    expect(medRes.flux[1]).toBeCloseTo(219.98506701571594, 10);
    expect(Number.isNaN(medRes.flux[2])).toBe(true);
    expect(medRes.flux[3]).toBeCloseTo(243.4950145035233, 10);

    expect(medRes.fluxError[0]).toBeCloseTo(14.332507079705357, 10);
    expect(medRes.fluxError[1]).toBeCloseTo(14.831893574851323, 10);
    expect(medRes.fluxError[2]).toBeCloseTo(1.5, 10);
    expect(medRes.fluxError[3]).toBeCloseTo(15.60432678789839, 10);

    expect(medRes.centroidCol[0]).toBeCloseTo(102.01735649233406, 10);
    expect(medRes.centroidCol[1]).toBeCloseTo(101.83935181601925, 10);
    expect(Number.isNaN(medRes.centroidCol[2])).toBe(true);
    expect(medRes.centroidCol[3]).toBeCloseTo(101.83749979123186, 10);

    expect(medRes.centroidRow[0]).toBeCloseTo(201.81535188943704, 10);
    expect(medRes.centroidRow[1]).toBeCloseTo(202.093659635861, 10);
    expect(Number.isNaN(medRes.centroidRow[2])).toBe(true);
    expect(medRes.centroidRow[3]).toBeCloseTo(202.0, 10);

    const meanRes = extractSapLightCurve(tpf, {
      aperture_mask: "threshold",
      flux_method: "mean",
    });
    expect(meanRes.flux[0]).toBeCloseTo(247.1717341926776, 10);
    expect(meanRes.flux[1]).toBeCloseTo(242.41039450439803, 10);
    expect(Number.isNaN(meanRes.flux[2])).toBe(true);
    expect(meanRes.flux[3]).toBeCloseTo(246.82623898688752, 10);

    expect(meanRes.fluxError[0]).toBeCloseTo(15.721696288654021, 10);
    expect(meanRes.fluxError[1]).toBeCloseTo(15.569534177501843, 10);
    expect(meanRes.fluxError[2]).toBeCloseTo(1.5, 10);
    expect(meanRes.fluxError[3]).toBeCloseTo(15.710704598676902, 10);
  });

  test("handles missing flux errors and all-non-finite errors cleanly", () => {
    const tpf = makeSyntheticTpf();
    tpf.pixelFrames!.errors = null;
    const noErr = extractSapLightCurve(tpf, { aperture_mask: [12] });
    expect(Array.from(noErr.fluxError).every(Number.isNaN)).toBe(true);

    // Errors present, but all NaN inside aperture on cadence 0
    tpf.pixelFrames!.errors = new Float64Array(4 * 25).fill(2);
    tpf.pixelFrames!.errors[12] = NaN;
    tpf.pixelFrames!.errors[13] = Infinity;
    const partialInf = extractSapLightCurve(tpf, { aperture_mask: [12, 13] });
    expect(Number.isNaN(partialInf.fluxError[0])).toBe(true);
    expect(partialInf.fluxError[1]).toBeCloseTo(Math.sqrt(8), 12);
  });
});

describe("aperture mask resolution and threshold masks", () => {
  test("resolves default, pipeline, threshold, all, null, background, empty, and custom masks", () => {
    const tpf = makeSyntheticTpf();
    const frames = tpf.pixelFrames!;

    // default with non-empty pipelineMask -> pipeline
    const defPipe = resolveSapApertureMask(frames, "default");
    expect(defPipe.resolvedMaskKind).toBe("pipeline");
    expect(defPipe.aperturePixels).toEqual([7, 11, 12, 13, 17]);

    // explicit pipeline
    const explicitPipe = resolveSapApertureMask(frames, "pipeline");
    expect(explicitPipe.resolvedMaskKind).toBe("pipeline");
    expect(explicitPipe.aperturePixels).toEqual([7, 11, 12, 13, 17]);

    // threshold with reference_pixel: null includes both disconnected stars
    const threshAll = resolveSapApertureMask(frames, "threshold", { reference_pixel: null });
    expect(threshAll.resolvedMaskKind).toBe("threshold");
    expect(threshAll.aperturePixels).toEqual([0, 7, 8, 11, 12, 13, 17, 18]);

    // threshold with reference_pixel: [0, 0] picks corner star only
    const threshCorner = resolveSapApertureMask(frames, "threshold", { reference_pixel: [0, 0] });
    expect(threshCorner.aperturePixels).toEqual([0]);

    // all and null select all 25 pixels
    expect(resolveSapApertureMask(frames, "all").aperturePixels).toHaveLength(25);
    expect(resolveSapApertureMask(frames, null).resolvedMaskKind).toBe("all");
    expect(resolveSapApertureMask(frames, null).aperturePixels).toHaveLength(25);

    // background selects pixels strictly below median (complement of threshold=0, reference_pixel=null)
    const medianImage = computeMedianImage(frames);
    const brightHalf = createThresholdMask(medianImage, frames.width, frames.height, 0, null);
    const bkg = resolveSapApertureMask(frames, "background");
    expect(bkg.resolvedMaskKind).toBe("background");
    expect(bkg.mask).toEqual(brightHalf.map((on) => !on));
    expect(bkg.aperturePixels.length).toBeGreaterThan(0);

    // empty mask yields warning and all-NaN outputs
    const emptyRes = extractSapLightCurve(tpf, { aperture_mask: "empty" });
    expect(emptyRes.diagnostics.resolvedMaskKind).toBe("empty");
    expect(emptyRes.diagnostics.aperturePixels).toEqual([]);
    expect(emptyRes.diagnostics.warnings).toContain("Warning: aperture mask contains zero pixels.");
    expect(Array.from(emptyRes.flux).every(Number.isNaN)).toBe(true);
    expect(Array.from(emptyRes.fluxError).every(Number.isNaN)).toBe(true);
    expect(Array.from(emptyRes.centroidCol).every(Number.isNaN)).toBe(true);
    expect(Array.from(emptyRes.centroidRow).every(Number.isNaN)).toBe(true);

    // custom index array deduplicates and sorts
    const customIdx = resolveSapApertureMask(frames, [17, 12, 17, 7]);
    expect(customIdx.resolvedMaskKind).toBe("custom");
    expect(customIdx.aperturePixels).toEqual([7, 12, 17]);

    // custom boolean array
    const customBoolMask = new Array<boolean>(25).fill(false);
    customBoolMask[3] = true;
    customBoolMask[24] = true;
    const customBool = resolveSapApertureMask(frames, customBoolMask);
    expect(customBool.resolvedMaskKind).toBe("custom");
    expect(customBool.aperturePixels).toEqual([3, 24]);

    // empty index array -> empty custom mask
    expect(resolveSapApertureMask(frames, []).aperturePixels).toEqual([]);
  });

  test("follows lightkurve missing-vs-empty pipelineMask distinction", () => {
    const tpf = makeSyntheticTpf();
    const frames = tpf.pixelFrames!;

    // Missing APERTURE HDU (pipelineMask: null) -> defaults to all True (like TargetPixelFile.pipeline_mask)
    const missingPipeFrames: SapPixelFrames = { ...frames, pipelineMask: null };
    const defaultWhenMissing = resolveSapApertureMask(missingPipeFrames, "default");
    expect(defaultWhenMissing.resolvedMaskKind).toBe("pipeline");
    expect(defaultWhenMissing.aperturePixels).toHaveLength(25);
    const explicitWhenMissing = resolveSapApertureMask(missingPipeFrames, "pipeline");
    expect(explicitWhenMissing.aperturePixels).toHaveLength(25);

    // Empty APERTURE HDU (all-false pipelineMask):
    // "default" falls back to "threshold", explicit "pipeline" throws
    const emptyPipeFrames: SapPixelFrames = {
      ...frames,
      pipelineMask: new Array<boolean>(25).fill(false),
    };
    const defaultFallback = resolveSapApertureMask(emptyPipeFrames, "default");
    expect(defaultFallback.resolvedMaskKind).toBe("threshold");
    expect(defaultFallback.aperturePixels).toEqual([7, 8, 11, 12, 13, 17, 18]);

    expect(() => resolveSapApertureMask(emptyPipeFrames, "pipeline")).toThrow("missing or empty");
  });

  test("validates invalid mask indices, mask shapes, and method options", () => {
    const tpf = makeSyntheticTpf();
    expect(() => extractSapLightCurve({ time: tpf.time, pixelFrames: null })).toThrow(
      "target pixel file",
    );
    expect(() => extractSapLightCurve(tpf, { aperture_mask: [25] })).toThrow(RangeError);
    expect(() => extractSapLightCurve(tpf, { aperture_mask: [-1] })).toThrow(RangeError);
    expect(() => extractSapLightCurve(tpf, { aperture_mask: [true, false] })).toThrow("length");
    expect(() => extractSapLightCurve(tpf, { flux_method: "invalid" as "sum" })).toThrow(
      "flux_method",
    );
    expect(() => extractSapLightCurve(tpf, { centroid_method: "invalid" as "moments" })).toThrow(
      "centroid_method",
    );
  });
});

describe("NaN and all-zero propagation, centroids, and cadenceRows reordering", () => {
  test("propagates NaN when all aperture pixels are non-finite or entire frame is zero, but not when only aperture is zero", () => {
    const width = 3;
    const height = 3;
    const frameSize = 9;
    const values = new Float64Array(4 * frameSize);
    // Cadence 0: normal
    values.set([1, 2, 3, 4, 10, 4, 3, 2, 1], 0);
    // Cadence 1: aperture [4] is NaN, outside pixels finite
    values.set([1, 2, 3, 4, NaN, 4, 3, 2, 1], frameSize);
    // Cadence 2: aperture [4] is 0, outside pixels non-zero -> flux should be 0 (not NaN)
    values.set([1, 0, 0, 0, 0, 0, 0, 0, 0], 2 * frameSize);
    // Cadence 3: entire TPF frame is 0 -> flux must propagate NaN
    values.set([0, 0, 0, 0, 0, 0, 0, 0, 0], 3 * frameSize);

    const input: SapInput = {
      time: Float64Array.of(0, 1, 2, 3),
      pixelFrames: {
        width,
        height,
        values,
        cadenceRows: Uint32Array.of(0, 1, 2, 3),
      },
    };

    const res = extractSapLightCurve(input, { aperture_mask: [4] });
    expect(res.flux[0]).toBe(10);
    expect(Number.isNaN(res.flux[1])).toBe(true);
    expect(res.flux[2]).toBe(0);
    expect(Number.isNaN(res.flux[3])).toBe(true);
  });

  test("preserves results under cadenceRows reordering and does not mutate inputs", () => {
    const original = makeSyntheticTpf();
    const valuesSnapshot = original.pixelFrames!.values.slice();
    const errorsSnapshot = original.pixelFrames!.errors!.slice();
    const rowsSnapshot = original.pixelFrames!.cadenceRows.slice();

    const refMoments = extractSapLightCurve(original, {
      aperture_mask: "threshold",
      flux_method: "sum",
      centroid_method: "moments",
    });
    const refQuad = extractSapLightCurve(original, {
      aperture_mask: "threshold",
      flux_method: "median",
      centroid_method: "quadratic",
    });

    // Inputs were not mutated
    expect(
      original.pixelFrames!.values.every((value, idx) => Object.is(value, valuesSnapshot[idx])),
    ).toBe(true);
    expect(
      original.pixelFrames!.errors!.every((value, idx) => Object.is(value, errorsSnapshot[idx])),
    ).toBe(true);
    expect(original.pixelFrames!.cadenceRows).toEqual(rowsSnapshot);

    // Permute stored frames in reverse order and remap cadenceRows
    const frameSize = 25;
    const perm = [3, 1, 0, 2]; // observation i stored at physical row perm[i]
    const permutedValues = new Float64Array(4 * frameSize);
    const permutedErrors = new Float64Array(4 * frameSize);
    for (let i = 0; i < 4; i++) {
      const srcOffset = i * frameSize;
      const dstOffset = perm[i] * frameSize;
      permutedValues.set(valuesSnapshot.subarray(srcOffset, srcOffset + frameSize), dstOffset);
      permutedErrors.set(errorsSnapshot.subarray(srcOffset, srcOffset + frameSize), dstOffset);
    }

    const reordered: SapInput = {
      time: original.time,
      pixelFrames: {
        ...original.pixelFrames!,
        values: permutedValues,
        errors: permutedErrors,
        cadenceRows: Uint32Array.from(perm),
      },
    };

    const reorderedMoments = extractSapLightCurve(reordered, {
      aperture_mask: "threshold",
      flux_method: "sum",
      centroid_method: "moments",
    });
    const reorderedQuad = extractSapLightCurve(reordered, {
      aperture_mask: "threshold",
      flux_method: "median",
      centroid_method: "quadratic",
    });

    expect(reorderedMoments.diagnostics.aperturePixels).toEqual(
      refMoments.diagnostics.aperturePixels,
    );
    for (let i = 0; i < 4; i++) {
      if (Number.isNaN(refMoments.flux[i])) {
        expect(Number.isNaN(reorderedMoments.flux[i])).toBe(true);
        expect(Number.isNaN(reorderedMoments.centroidCol[i])).toBe(true);
        expect(Number.isNaN(reorderedMoments.centroidRow[i])).toBe(true);
      } else {
        expect(reorderedMoments.flux[i]).toBeCloseTo(refMoments.flux[i], 12);
        expect(reorderedMoments.centroidCol[i]).toBeCloseTo(refMoments.centroidCol[i], 12);
        expect(reorderedMoments.centroidRow[i]).toBeCloseTo(refMoments.centroidRow[i], 12);
      }
      expect(reorderedMoments.fluxError[i]).toBeCloseTo(refMoments.fluxError[i], 12);

      if (Number.isNaN(refQuad.centroidCol[i])) {
        expect(Number.isNaN(reorderedQuad.centroidCol[i])).toBe(true);
        expect(Number.isNaN(reorderedQuad.centroidRow[i])).toBe(true);
      } else {
        expect(reorderedQuad.centroidCol[i]).toBeCloseTo(refQuad.centroidCol[i], 12);
        expect(reorderedQuad.centroidRow[i]).toBeCloseTo(refQuad.centroidRow[i], 12);
      }
    }
  });

  test("estimateCentroids helpers apply column/row defaults (0) and custom offsets consistently", () => {
    const frames: SapPixelFrames = {
      width: 3,
      height: 3,
      values: Float32Array.of(0, 1, 0, 1, 10, 1, 0, 1, 0),
      cadenceRows: Uint32Array.of(0),
    };
    const mask = new Array<boolean>(9).fill(true);

    const m0 = estimateCentroidsMoments(frames, mask);
    const q0 = estimateCentroidsQuadratic(frames, mask);
    expect(m0.centroidCol[0]).toBeCloseTo(1, 12);
    expect(m0.centroidRow[0]).toBeCloseTo(1, 12);
    expect(q0.centroidCol[0]).toBeCloseTo(1, 12);
    expect(q0.centroidRow[0]).toBeCloseTo(1, 12);

    const shifted = estimateCentroids({ ...frames, column: 42, row: 77 }, mask, "moments");
    expect(shifted.centroidCol[0]).toBeCloseTo(43, 12);
    expect(shifted.centroidRow[0]).toBeCloseTo(78, 12);

    const shiftedQuad = estimateCentroids({ ...frames, column: 42, row: 77 }, mask, "quadratic");
    expect(shiftedQuad.centroidCol[0]).toBeCloseTo(43, 12);
    expect(shiftedQuad.centroidRow[0]).toBeCloseTo(78, 12);
  });
});
