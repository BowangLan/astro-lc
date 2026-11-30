import type { AstroEngine } from "../../../lib/astro/engine/astro-engine";
import type { AstroExecutionProvenance } from "../../../lib/astro/engine/astro-engine-types";
import type { LightCurveData } from "../../../lib/lightcurve/light-curve-data";
import type { PldMask, PldOptions } from "../../../lib/correctors/pldcorrector/pld-types";
import type { SffOptions } from "../../../lib/correctors/sffcorrector/sff-types";
import { resolveSapApertureMask } from "../../../lib/photometry/sap/sap-photometry";
import type { SapMask, SapOptions } from "../../../lib/photometry/sap/sap-types";
import type { FitsObservation } from "../model/fits";
import type { ActiveLayerConfig, CadenceMaskPolicy, MaskPreset } from "../model/light-curve-layer";
import {
  observationTimeMetadata,
  validateObservationCadences,
} from "../model/studio-curve-adapter";

export interface ComputedLayerCurve {
  curve: LightCurveData;
  warnings: readonly string[];
  aperturePixels?: readonly number[];
  execution: readonly AstroExecutionProvenance[];
}

function buildCadenceMask(observation: FitsObservation, policy: CadenceMaskPolicy) {
  if (policy !== "unflagged" || !observation.quality) return undefined;
  return Array.from(observation.quality.flags, (flag) => flag === 0);
}

function toSapMask(preset: MaskPreset, pixels?: readonly number[]): SapMask {
  return preset === "custom" ? (pixels ?? []) : preset;
}

function toPldMask(preset: MaskPreset, pixels?: readonly number[]): PldMask {
  if (preset === "custom") return pixels ?? [];
  return preset === "default" ? "threshold" : preset;
}

/** Saved SFF boundaries use observation cadence indices, not rows in a subset curve. */
function sffBreakIndices(
  boundaries: readonly number[] | null,
  sourceIndices: Uint32Array | undefined,
  observationLength: number,
): readonly number[] | null {
  if (boundaries === null || !sourceIndices) return boundaries;
  const mapped: number[] = [];
  for (const boundary of boundaries) {
    if (!Number.isInteger(boundary) || boundary < 0 || boundary >= observationLength) {
      throw new RangeError(`SFF break index ${boundary} is outside the observation cadence range.`);
    }
    const row = sourceIndices.findIndex((index) => index >= boundary);
    // Boundaries before/after every retained sample create no extra window.
    if (row > 0) mapped.push(row);
  }
  return [...new Set(mapped)].sort((a, b) => a - b);
}

/** Adapts studio settings to scientific operations; no implementation is chosen here. */
export async function computeLayerCurve(
  engine: AstroEngine,
  observation: FitsObservation,
  config: ActiveLayerConfig,
): Promise<ComputedLayerCurve> {
  const timeMetadata = observationTimeMetadata(observation);
  const pixelInput = { time: observation.time, pixelFrames: observation.pixelFrames };
  if (config.method === "sap") {
    const referencePixel: SapOptions["reference_pixel"] =
      config.referencePixelMode === "all"
        ? null
        : config.referencePixelMode === "custom"
          ? [config.referencePixelCol, config.referencePixelRow]
          : "center";
    const { result, provenance } = await engine.run("photometry.sap", {
      input: pixelInput,
      options: {
        aperture_mask: toSapMask(config.apertureMask, config.customPixels),
        flux_method: config.fluxMethod,
        centroid_method: config.centroidMethod,
        threshold: config.threshold,
        reference_pixel: referencePixel,
      },
      timeMetadata,
      fluxUnit: observation.pixelFrames?.unit,
    });
    return {
      curve: result.curve,
      warnings: result.diagnostics.warnings,
      aperturePixels: result.diagnostics.aperturePixels,
      execution: [provenance],
    };
  }

  if (config.method === "pld") {
    if (!observation.pixelFrames) {
      throw new Error("PLD requires a Target Pixel File with pixel frames.");
    }
    const options: PldOptions = {
      pld_order: config.pldOrder,
      pca_components: config.pcaComponents,
      pld_aperture_mask:
        config.pldApertureMask === "auto"
          ? undefined
          : toPldMask(config.pldApertureMask, config.pldCustomPixels),
      background_aperture_mask: toPldMask(
        config.backgroundApertureMask,
        config.backgroundCustomPixels,
      ),
      spline_n_knots: config.splineNKnots,
      spline_degree: config.splineDegree,
      normalize_background_pixels: config.normalizeBackgroundPixels,
      restore_trend: config.restoreTrend,
      sparse: config.sparse,
      cadence_mask: buildCadenceMask(observation, config.cadenceMask),
      sigma: config.sigma,
      niters: config.niters,
      propagate_errors: config.propagateErrors,
      random_seed: config.randomSeed ?? undefined,
    };
    const aperturePixels =
      config.apertureMask === "threshold"
        ? undefined
        : resolveSapApertureMask(
            observation.pixelFrames,
            toSapMask(config.apertureMask, config.customPixels),
          ).aperturePixels;
    const { result, provenance } = await engine.run("correctors.pld", {
      input: { ...pixelInput, mission: observation.mission },
      aperturePixels,
      options,
      timeMetadata,
      fluxUnit: observation.pixelFrames.unit,
    });
    return {
      curve: result.curve,
      warnings: result.diagnostics.warnings,
      aperturePixels: result.diagnostics.aperturePixels,
      execution: [provenance],
    };
  }

  let flux: Float32Array | Float64Array;
  let fluxError: Float32Array | Float64Array | null | undefined;
  let time = observation.time;
  let sourceIndices: Uint32Array | undefined;
  let centroidCol: Float64Array;
  let centroidRow: Float64Array;
  let fluxUnit: string | null | undefined;
  let aperturePixels: readonly number[] | undefined;
  const warnings: string[] = [];
  const execution: AstroExecutionProvenance[] = [];

  if (config.inputSource === "tpf") {
    const { result, provenance } = await engine.run("photometry.sap", {
      input: pixelInput,
      options: {
        aperture_mask: toSapMask(config.apertureMask, config.customPixels),
        flux_method: config.fluxMethod,
        centroid_method: config.centroidMethod,
      },
      timeMetadata,
      fluxUnit: observation.pixelFrames?.unit,
    });
    validateObservationCadences(result.curve, observation.time);
    if (
      result.centroidCol.length !== result.curve.time.length ||
      result.centroidRow.length !== result.curve.time.length
    ) {
      throw new Error("Computed SAP centroids must align with its light curve.");
    }
    // Correction windows operate in observation order. Reorder every column
    // together while keeping the extraction's scientific result untouched.
    const order = Array.from(result.curve.sourceIndices.keys()).sort(
      (a, b) => result.curve.sourceIndices[a] - result.curve.sourceIndices[b],
    );
    time = Float64Array.from(order, (row) => result.curve.time[row]);
    sourceIndices = Uint32Array.from(order, (row) => result.curve.sourceIndices[row]);
    flux =
      result.curve.flux instanceof Float32Array
        ? Float32Array.from(order, (row) => result.curve.flux[row])
        : Float64Array.from(order, (row) => result.curve.flux[row]);
    const errors = result.curve.fluxError;
    fluxError =
      errors instanceof Float32Array
        ? Float32Array.from(order, (row) => errors[row])
        : errors
          ? Float64Array.from(order, (row) => errors[row])
          : undefined;
    centroidCol = Float64Array.from(order, (row) => result.centroidCol[row]);
    centroidRow = Float64Array.from(order, (row) => result.centroidRow[row]);
    fluxUnit = result.curve.fluxUnit;
    aperturePixels = result.diagnostics.aperturePixels;
    warnings.push(...result.diagnostics.warnings);
    execution.push(provenance);
  } else {
    const selected = observation.series.find((series) => series.name === config.seriesName);
    if (!selected) throw new Error("Selected source flux series was not found.");
    if (!observation.centroids) {
      throw new Error("This FITS file does not contain centroid columns for SFF.");
    }
    flux = selected.flux;
    fluxError = selected.fluxError;
    centroidCol = observation.centroids.col;
    centroidRow = observation.centroids.row;
    fluxUnit = selected.unit;
  }

  const cadenceMask = buildCadenceMask(observation, config.cadenceMask);
  const options: SffOptions = {
    windows: config.windows,
    bins: config.bins,
    timescale: config.timescale,
    breakindex: sffBreakIndices(config.breakindex, sourceIndices, observation.time.length),
    degree: config.degree,
    restore_trend: config.restoreTrend,
    sparse: config.sparse,
    cadence_mask:
      cadenceMask && sourceIndices
        ? Array.from(sourceIndices, (index) => cadenceMask[index])
        : cadenceMask,
    sigma: config.sigma,
    niters: config.niters,
    propagate_errors: config.propagateErrors,
    random_seed: config.randomSeed ?? undefined,
  };
  const { result, provenance } = await engine.run("correctors.sff", {
    input: {
      time,
      flux,
      fluxError,
      centroidCol,
      centroidRow,
      unit: fluxUnit,
      mission: observation.mission,
    },
    options,
    sourceIndices,
    timeMetadata,
    fluxUnit,
  });
  warnings.push(...result.diagnostics.warnings);
  execution.push(provenance);
  return { curve: result.curve, warnings, aperturePixels, execution };
}
