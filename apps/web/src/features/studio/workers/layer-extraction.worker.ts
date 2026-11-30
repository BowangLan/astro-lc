import { extractPldFlux } from "../../../lib/correctors/pldcorrector/pldcorrector";
import type { PldMask, PldOptions } from "../../../lib/correctors/pldcorrector/pld-types";
import { correctSffLightCurve } from "../../../lib/correctors/sffcorrector/sffcorrector";
import type { SffOptions } from "../../../lib/correctors/sffcorrector/sff-types";
import {
  extractSapLightCurve,
  resolveSapApertureMask,
} from "../../../lib/photometry/sap/sap-photometry";
import type { SapMask, SapOptions } from "../../../lib/photometry/sap/sap-types";
import type { FitsObservation } from "../model/fits";
import type { CadenceMaskPolicy, MaskPreset } from "../model/light-curve-layer";
import type { LayerWorkerRequest, LayerWorkerResponse } from "./layer-extraction-protocol";

let observation: FitsObservation | null = null;

function buildCadenceMask(obs: FitsObservation, policy: CadenceMaskPolicy): boolean[] | undefined {
  if (policy !== "unflagged" || !obs.quality) return undefined;
  const flags = obs.quality.flags;
  return Array.from({ length: obs.time.length }, (_, i) => flags[i] === 0);
}

function toSapMask(preset: MaskPreset, customPixels?: readonly number[]): SapMask {
  if (preset === "custom") return customPixels ?? [];
  return preset;
}

function toPldMask(preset: MaskPreset, customPixels?: readonly number[]): PldMask {
  if (preset === "custom") return customPixels ?? [];
  if (preset === "default") return "threshold";
  return preset;
}

self.onmessage = ({ data }: MessageEvent<LayerWorkerRequest>) => {
  if (data.type === "initialize") {
    observation = data.observation;
    return;
  }

  const { id, key, config } = data;
  try {
    if (!observation) throw new Error("The observation is not available.");

    let flux: Float64Array;
    let fluxError: Float64Array | undefined;
    let warnings: readonly string[] = [];
    let aperturePixels: readonly number[] | undefined;

    if (config.method === "sap") {
      const referencePixel: SapOptions["reference_pixel"] =
        config.referencePixelMode === "all"
          ? null
          : config.referencePixelMode === "custom"
            ? [config.referencePixelCol, config.referencePixelRow]
            : "center";
      const result = extractSapLightCurve(
        { time: observation.time, pixelFrames: observation.pixelFrames },
        {
          aperture_mask: toSapMask(config.apertureMask, config.customPixels),
          flux_method: config.fluxMethod,
          centroid_method: config.centroidMethod,
          threshold: config.threshold,
          reference_pixel: referencePixel,
        },
      );
      flux = result.flux;
      fluxError = result.fluxError;
      warnings = result.diagnostics.warnings;
      aperturePixels = result.diagnostics.aperturePixels;
    } else if (config.method === "pld") {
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
      const targetPixels =
        config.apertureMask === "threshold"
          ? undefined
          : resolveSapApertureMask(
              observation.pixelFrames,
              toSapMask(config.apertureMask, config.customPixels),
            ).aperturePixels;
      const result = extractPldFlux(observation, targetPixels, options);
      flux = result.flux;
      fluxError = result.fluxError;
      warnings = result.diagnostics.warnings;
      aperturePixels = result.diagnostics.aperturePixels;
    } else {
      // SFF
      let inputFlux: Float64Array;
      let inputError: Float64Array | null | undefined;
      let centroidCol: Float64Array;
      let centroidRow: Float64Array;
      let unit: string | null | undefined;
      const combinedWarnings: string[] = [];

      if (config.inputSource === "tpf") {
        const sap = extractSapLightCurve(
          { time: observation.time, pixelFrames: observation.pixelFrames },
          {
            aperture_mask: toSapMask(config.apertureMask, config.customPixels),
            flux_method: config.fluxMethod,
            centroid_method: config.centroidMethod,
          },
        );
        inputFlux = sap.flux;
        inputError = sap.fluxError;
        centroidCol = sap.centroidCol;
        centroidRow = sap.centroidRow;
        unit = observation.pixelFrames?.unit;
        aperturePixels = sap.diagnostics.aperturePixels;
        combinedWarnings.push(...sap.diagnostics.warnings);
      } else {
        const selected = observation.series.find((s) => s.name === config.seriesName);
        if (!selected) throw new Error("Selected source flux series was not found.");
        if (!observation.centroids) {
          throw new Error("This FITS file does not contain centroid columns for SFF.");
        }
        inputFlux = selected.flux;
        inputError = selected.fluxError;
        centroidCol = observation.centroids.col;
        centroidRow = observation.centroids.row;
        unit = selected.unit;
      }

      const sffOptions: SffOptions = {
        windows: config.windows,
        bins: config.bins,
        timescale: config.timescale,
        breakindex: config.breakindex,
        degree: config.degree,
        restore_trend: config.restoreTrend,
        sparse: config.sparse,
        cadence_mask: buildCadenceMask(observation, config.cadenceMask),
        sigma: config.sigma,
        niters: config.niters,
        propagate_errors: config.propagateErrors,
        random_seed: config.randomSeed ?? undefined,
      };
      const result = correctSffLightCurve(
        {
          time: observation.time,
          flux: inputFlux,
          fluxError: inputError,
          centroidCol,
          centroidRow,
          unit,
          mission: observation.mission,
        },
        sffOptions,
      );
      flux = result.flux;
      fluxError = result.fluxError;
      combinedWarnings.push(...result.diagnostics.warnings);
      warnings = combinedWarnings;
    }

    if (!flux.some(Number.isFinite)) {
      throw new Error(warnings.join(" ") || "Extraction returned no finite flux values.");
    }

    const response: LayerWorkerResponse = {
      type: "result",
      id,
      key,
      flux,
      fluxError,
      warnings,
      aperturePixels,
    };
    const transfer: ArrayBufferLike[] = [flux.buffer];
    if (fluxError && fluxError.buffer !== flux.buffer) transfer.push(fluxError.buffer);
    self.postMessage(response, { transfer });
  } catch (error) {
    const response: LayerWorkerResponse = {
      type: "error",
      id,
      key,
      message:
        error instanceof Error
          ? error.message
          : `${config.method.toUpperCase()} extraction failed.`,
    };
    self.postMessage(response);
  }
};
