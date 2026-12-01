import { correctCbvLightCurve } from "../../correctors/cbvcorrector/cbvcorrector";
import { extractPldFlux } from "../../correctors/pldcorrector/pldcorrector";
import { correctSffLightCurve } from "../../correctors/sffcorrector/sffcorrector";
import { flattenLightCurve } from "../../lightcurve/flatten/flatten-lightcurve";
import { foldLightCurve } from "../../lightcurve/fold/fold-lightcurve";
import { binLightCurve } from "../../lightcurve/bin/bin-lightcurve";
import type { LightCurveData } from "../../lightcurve/light-curve-data";
import { searchPeriods } from "../../periodogram/period-search/period-search";
import type {
  PeriodogramMethod,
  PeriodSearchOptions,
} from "../../periodogram/period-search/period-search-types";
import { extractPrfLightCurve } from "../../photometry/prf/prf-photometry";
import { extractSapLightCurve } from "../../photometry/sap/sap-photometry";
import { AstroEngine } from "./astro-engine";
import type {
  AstroCurveContext,
  AstroImplementation,
  AstroImplementationSelection,
  AstroPeriodogramResult,
} from "./astro-engine-types";
import type { FluxInput } from "../../lightcurve/light-curve-data";

export const typescriptAstroImplementationId = "typescript";
/** Adapter contract version; upstream algorithm revisions remain in diagnostics.reference. */
export const typescriptAstroImplementationVersion = "1";

function curveResult(
  time: Float64Array,
  result: { flux: Float32Array | Float64Array; fluxError?: Float32Array | Float64Array },
  context: AstroCurveContext,
): LightCurveData {
  if (
    time.length !== result.flux.length ||
    (result.fluxError && result.fluxError.length !== time.length) ||
    (context.sourceIndices && context.sourceIndices.length !== time.length)
  ) {
    throw new Error("Astronomy curve columns and source indices must have matching lengths.");
  }
  return {
    time,
    flux: result.flux,
    fluxError: result.fluxError,
    sourceIndices:
      context.sourceIndices ?? Uint32Array.from({ length: time.length }, (_, index) => index),
    timeMetadata: context.timeMetadata,
    fluxUnit: context.fluxUnit,
  };
}

function periodogram(
  input: FluxInput,
  options: Omit<PeriodSearchOptions, "method">,
  method: PeriodogramMethod,
): AstroPeriodogramResult {
  const result = searchPeriods(input, { ...options, method });
  return {
    ...result,
    curve: {
      ...result.curve,
      timeMetadata: input.timeMetadata,
      // flattenLightCurve divides flux by a trend, yielding relative flux.
      fluxUnit: options.flatten ? "relative" : input.fluxUnit,
    },
    method,
    powerNormalization: method === "bls" ? "box-log-likelihood" : "amplitude",
    powerUnit: method === "bls" ? null : options.flatten ? "relative" : (input.fluxUnit ?? null),
  };
}

/** Existing numerical implementations, unchanged, adapted to complete scientific contracts. */
export function createTypeScriptAstroImplementation(): AstroImplementation {
  return {
    id: typescriptAstroImplementationId,
    version: typescriptAstroImplementationVersion,
    operations: {
      "photometry.sap": (request) => {
        const result = extractSapLightCurve(request.input, request.options);
        return {
          curve: curveResult(request.input.time, result, request),
          centroidCol: result.centroidCol,
          centroidRow: result.centroidRow,
          diagnostics: result.diagnostics,
        };
      },
      "correctors.pld": (request) => {
        const result = extractPldFlux(request.input, request.aperturePixels, request.options);
        return {
          curve: curveResult(request.input.time, result, request),
          diagnostics: result.diagnostics,
        };
      },
      "correctors.sff": (request) => {
        const result = correctSffLightCurve(request.input, request.options);
        return {
          curve: curveResult(request.input.time, result, {
            ...request,
            fluxUnit: request.fluxUnit ?? request.input.unit,
          }),
          diagnostics: result.diagnostics,
        };
      },
      "correctors.cbv": (request) => {
        const result = correctCbvLightCurve(request.input, request.options);
        return {
          curve: curveResult(request.input.time, result, {
            ...request,
            fluxUnit: request.fluxUnit ?? request.input.unit,
          }),
          diagnostics: result.diagnostics,
        };
      },
      "photometry.prf": (request) => {
        const result = extractPrfLightCurve(request.input, request.options);
        return {
          curve: curveResult(request.input.time, result, request),
          diagnostics: result.diagnostics,
        };
      },
      "lightcurve.flatten": (request) => {
        const result = flattenLightCurve(request.input, request.options);
        return {
          ...result,
          curve: {
            ...result.curve,
            timeMetadata: request.input.timeMetadata,
            fluxUnit: "relative",
          },
        };
      },
      "lightcurve.fold": (request) => {
        const result = foldLightCurve(request.input, request.period, request.epoch);
        return {
          ...result,
          timeMetadata: { unit: request.input.timeMetadata?.unit ?? "d" },
          fluxUnit: request.input.fluxUnit,
        };
      },
      "lightcurve.bin": (request) => binLightCurve(request.input, request.binSize),
      "periodogram.bls": (request) => periodogram(request.input, request.options, "bls"),
      "periodogram.lomb-scargle": (request) =>
        periodogram(request.input, request.options, "lomb-scargle"),
    },
  };
}

/** Worker-owned factory. Additional browser implementations can be supplied per operation. */
export function createTypeScriptAstroEngine(
  additionalImplementations: readonly AstroImplementation[] = [],
  selection: AstroImplementationSelection = {},
): AstroEngine {
  return new AstroEngine(
    [createTypeScriptAstroImplementation(), ...additionalImplementations],
    selection,
  );
}
