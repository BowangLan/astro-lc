import type { AstroEngine } from "../../../lib/astro/engine/astro-engine";
import type { FitsObservation } from "../model/fits";
import { alignCurveToObservation, observationTimeMetadata } from "../model/studio-curve-adapter";

/** Default processing is an explicit computation after FITS decoding, not a parser side effect. */
export async function applyDefaultPld(
  engine: AstroEngine,
  observation: FitsObservation,
): Promise<FitsObservation> {
  if (!observation.series.some((series) => series.processing?.method === "pld")) return observation;
  const source = observation.series[0];
  try {
    const { result, provenance } = await engine.run("correctors.pld", {
      input: {
        time: observation.time,
        pixelFrames: observation.pixelFrames,
        mission: observation.mission,
      },
      timeMetadata: observationTimeMetadata(observation),
      fluxUnit: source.unit,
    });
    const aligned = alignCurveToObservation(result.curve, observation.time);
    return {
      ...observation,
      series: [
        {
          name: "PLD Flux",
          unit: result.curve.fluxUnit === undefined ? source.unit : result.curve.fluxUnit,
          ...aligned,
          processing: {
            method: "pld",
            status: "ready",
            weighting: result.diagnostics.weighting,
            message: result.diagnostics.warnings.length
              ? result.diagnostics.warnings.join(" ")
              : undefined,
            curve: result.curve,
            execution: [provenance],
          },
        },
      ],
      aperture: {
        kind: "threshold",
        pixels: result.diagnostics.aperturePixels,
        pixelCount: result.diagnostics.aperturePixels.length,
      },
    };
  } catch (error) {
    return {
      ...observation,
      series: [
        {
          name: "PLD Flux",
          unit: source.unit,
          flux: new Float64Array(observation.time.length).fill(NaN),
          processing: {
            method: "pld",
            status: "unavailable",
            message: error instanceof Error ? error.message : "PLD extraction failed.",
          },
        },
      ],
    };
  }
}
