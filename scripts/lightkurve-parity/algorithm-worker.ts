/** Test-only config adapter. Numerical implementations are the actual library modules.
 * Frontend FITS decoding and the UI's no-finite-flux rejection are excluded.
 */
import { extractPldFlux } from "../../apps/web/src/lib/correctors/pldcorrector/pldcorrector";
import type { PldMask, PldOptions } from "../../apps/web/src/lib/correctors/pldcorrector/pld-types";
import { correctSffLightCurve } from "../../apps/web/src/lib/correctors/sffcorrector/sffcorrector";
import {
  extractSapLightCurve,
  resolveSapApertureMask,
} from "../../apps/web/src/lib/photometry/sap/sap-photometry";
import type { SapMask } from "../../apps/web/src/lib/photometry/sap/sap-types";
import type { FitsObservation } from "../../apps/web/src/features/studio/model/fits";
import type {
  ActiveLayerConfig,
  MaskPreset,
} from "../../apps/web/src/features/studio/model/light-curve-layer";

let observation: FitsObservation;
let preserveSourceDtype = true;
const sapMask = (preset: MaskPreset, pixels?: readonly number[]): SapMask =>
  preset === "custom" ? (pixels ?? []) : preset;
const pldMask = (preset: MaskPreset, pixels?: readonly number[]): PldMask =>
  preset === "default" ? "threshold" : (sapMask(preset, pixels) as PldMask);

function extract(config: ActiveLayerConfig) {
  const mask = sapMask(config.apertureMask, config.customPixels);
  if (config.method === "sap") {
    const result = extractSapLightCurve(observation, {
      aperture_mask: mask,
      flux_method: config.fluxMethod,
      centroid_method: config.centroidMethod,
      threshold: config.threshold,
      reference_pixel:
        config.referencePixelMode === "all"
          ? null
          : config.referencePixelMode === "custom"
            ? [config.referencePixelCol, config.referencePixelRow]
            : "center",
    });
    return {
      ...result,
      aperturePixels: result.diagnostics.aperturePixels,
      warnings: result.diagnostics.warnings,
    };
  }
  const cadenceMask =
    config.cadenceMask === "unflagged" && observation.quality
      ? Array.from(observation.quality.flags, (flag) => flag === 0)
      : undefined;
  if (config.method === "pld") {
    const options: PldOptions = {
      pld_order: config.pldOrder,
      pca_components: config.pcaComponents,
      pld_aperture_mask:
        config.pldApertureMask === "auto"
          ? undefined
          : pldMask(config.pldApertureMask, config.pldCustomPixels),
      background_aperture_mask: pldMask(
        config.backgroundApertureMask,
        config.backgroundCustomPixels,
      ),
      spline_n_knots: config.splineNKnots,
      spline_degree: config.splineDegree,
      normalize_background_pixels: config.normalizeBackgroundPixels,
      restore_trend: config.restoreTrend,
      sparse: config.sparse,
      cadence_mask: cadenceMask,
      sigma: config.sigma,
      niters: config.niters,
      propagate_errors: config.propagateErrors,
      random_seed: config.randomSeed ?? undefined,
    };
    const pixels =
      config.apertureMask === "threshold"
        ? undefined
        : resolveSapApertureMask(observation.pixelFrames!, mask).aperturePixels;
    const result = extractPldFlux(observation, pixels, options);
    return {
      ...result,
      aperturePixels: result.diagnostics.aperturePixels,
      warnings: result.diagnostics.warnings,
    };
  }
  let input;
  let aperturePixels: number[] | undefined;
  if (config.inputSource === "tpf") {
    const sap = extractSapLightCurve(observation, {
      aperture_mask: mask,
      flux_method: config.fluxMethod,
      centroid_method: config.centroidMethod,
    });
    aperturePixels = sap.diagnostics.aperturePixels;
    // Native aperture photometry preserves the source array's dtype. Keep it
    // across the test-only boundary instead of widening it in UI layer state.
    const FluxStorage =
      preserveSourceDtype && observation.pixelFrames!.values instanceof Float32Array
        ? Float32Array
        : Float64Array;
    const ErrorStorage =
      preserveSourceDtype && observation.pixelFrames!.errors instanceof Float32Array
        ? Float32Array
        : Float64Array;
    input = {
      time: observation.time,
      flux: FluxStorage.from(sap.flux),
      fluxError: ErrorStorage.from(sap.fluxError),
      centroidCol: sap.centroidCol,
      centroidRow: sap.centroidRow,
      mission: observation.mission,
      unit: observation.pixelFrames!.unit,
    };
  } else {
    const selected = observation.series.find((series) => series.name === config.seriesName)!;
    input = {
      time: observation.time,
      flux: selected.flux,
      fluxError: selected.fluxError,
      centroidCol: observation.centroids!.col,
      centroidRow: observation.centroids!.row,
      mission: observation.mission,
      unit: selected.unit,
    };
  }
  const result = correctSffLightCurve(input as Parameters<typeof correctSffLightCurve>[0], {
    windows: config.windows,
    bins: config.bins,
    timescale: config.timescale,
    breakindex: config.breakindex,
    degree: config.degree,
    restore_trend: config.restoreTrend,
    sparse: config.sparse,
    cadence_mask: cadenceMask,
    sigma: config.sigma,
    niters: config.niters,
    propagate_errors: config.propagateErrors,
    random_seed: config.randomSeed ?? undefined,
  });
  return { ...result, aperturePixels, warnings: result.diagnostics.warnings };
}

self.onmessage = ({ data }) => {
  if (data.type === "initialize") {
    observation = data.observation;
    preserveSourceDtype = data.preserveSourceDtype !== false;
    return;
  }
  try {
    const result = extract(data.config);
    self.postMessage({
      type: "result",
      id: data.id,
      key: data.key,
      flux: result.flux,
      fluxError: result.fluxError,
      aperturePixels: result.aperturePixels,
      warnings: result.warnings,
    });
  } catch (error) {
    self.postMessage({
      type: "error",
      id: data.id,
      key: data.key,
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
