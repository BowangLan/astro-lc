import type { CbvDiagnostics, CbvInput, CbvOptions } from "../../correctors/cbvcorrector/cbv-types";
import type { PldDiagnostics, PldInput, PldOptions } from "../../correctors/pldcorrector/pld-types";
import type { SffDiagnostics, SffInput, SffOptions } from "../../correctors/sffcorrector/sff-types";
import type { FlattenOptions } from "../../lightcurve/flatten/flatten-lightcurve";
import type { BinnedLightCurve } from "../../lightcurve/bin/bin-lightcurve";
import type {
  FluxInput,
  FoldedFlux,
  LightCurveData,
  LightCurveTimeMetadata,
} from "../../lightcurve/light-curve-data";
import type {
  PeriodogramMethod,
  PeriodSearchOptions,
  PeriodSearchResult,
} from "../../periodogram/period-search/period-search-types";
import type { PrfDiagnostics, PrfInput, PrfOptions } from "../../photometry/prf/prf-types";
import type { SapDiagnostics, SapInput, SapOptions } from "../../photometry/sap/sap-types";

/** Source identity and units supplied at the application integration boundary. */
export interface AstroCurveContext {
  sourceIndices?: Uint32Array;
  timeMetadata?: LightCurveTimeMetadata;
  fluxUnit?: string | null;
}

export interface AstroLightCurveResult<Diagnostics> {
  curve: LightCurveData;
  diagnostics: Diagnostics;
}

export interface AstroSapResult extends AstroLightCurveResult<SapDiagnostics> {
  centroidCol: Float64Array;
  centroidRow: Float64Array;
}

export interface AstroPeriodogramResult extends PeriodSearchResult {
  method: PeriodogramMethod;
  /** Declared scientific meaning; adapters must not silently relabel another normalization. */
  powerNormalization:
    | "box-log-likelihood"
    | "fraction-of-variance"
    | "amplitude"
    | "psd"
    | "standard"
    | "log-likelihood";
  /** null means the implementation has not declared a physical power unit. */
  powerUnit: string | null;
}

/** Operations are scientific methods. Implementation IDs describe how they are executed. */
export interface AstroOperationRequests {
  "photometry.sap": AstroCurveContext & { input: SapInput; options?: SapOptions };
  "correctors.pld": AstroCurveContext & {
    input: PldInput;
    aperturePixels?: readonly number[];
    options?: PldOptions;
  };
  "correctors.sff": AstroCurveContext & { input: SffInput; options?: SffOptions };
  "correctors.cbv": AstroCurveContext & { input: CbvInput; options?: CbvOptions };
  "photometry.prf": AstroCurveContext & { input: PrfInput; options?: PrfOptions };
  "lightcurve.flatten": { input: FluxInput; options?: FlattenOptions };
  "lightcurve.fold": { input: FluxInput; period: number; epoch?: number };
  "lightcurve.bin": { input: FluxInput; binSize: number };
  "periodogram.bls": { input: FluxInput; options: Omit<PeriodSearchOptions, "method"> };
  "periodogram.lomb-scargle": { input: FluxInput; options: Omit<PeriodSearchOptions, "method"> };
}

export interface AstroOperationResults {
  "photometry.sap": AstroSapResult;
  "correctors.pld": AstroLightCurveResult<PldDiagnostics>;
  "correctors.sff": AstroLightCurveResult<SffDiagnostics>;
  "correctors.cbv": AstroLightCurveResult<CbvDiagnostics>;
  "photometry.prf": AstroLightCurveResult<PrfDiagnostics>;
  "lightcurve.flatten": { curve: FluxInput; trend: Float64Array };
  "lightcurve.fold": FoldedFlux;
  "lightcurve.bin": BinnedLightCurve;
  "periodogram.bls": AstroPeriodogramResult;
  "periodogram.lomb-scargle": AstroPeriodogramResult;
}

export type AstroOperation = keyof AstroOperationRequests;
export type AstroImplementationSelection = Partial<Record<AstroOperation, string>>;

export interface AstroExecutionProvenance {
  operation: AstroOperation;
  implementationId: string;
  implementationVersion: string;
}

export interface AstroExecutionResult<Operation extends AstroOperation> {
  result: AstroOperationResults[Operation];
  provenance: AstroExecutionProvenance;
}

export interface AstroRunOptions {
  implementationId?: string;
  signal?: AbortSignal;
}

export interface AstroOperationContext {
  signal?: AbortSignal;
}

export type AstroOperationHandlers = {
  [Operation in AstroOperation]?: (
    request: AstroOperationRequests[Operation],
    context: AstroOperationContext,
  ) => AstroOperationResults[Operation] | Promise<AstroOperationResults[Operation]>;
};

/**
 * A browser-local implementation may provide just one operation. Import a WASM
 * module/runtime inside initialize(); the engine runs jobs serially per implementation.
 * Inputs are borrowed until the handler resolves and must not be mutated. Results
 * may reference input or runtime memory: the engine snapshots them before returning.
 * No Python proxies, functions, DOM nodes, or runtime handles belong in results.
 */
export interface AstroImplementation {
  id: string;
  version: string;
  operations: AstroOperationHandlers;
  initialize?: () => void | Promise<void>;
  dispose?: () => void | Promise<void>;
}
