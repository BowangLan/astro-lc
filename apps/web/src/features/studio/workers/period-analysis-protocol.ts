import type { AstroExecutionProvenance } from "@/lib/astro/engine/astro-engine-types";
import type { FluxInput } from "../../../lib/lightcurve/light-curve-data";
import type { PeriodAnalysisTrace } from "../computation/period-computation";
import type {
  PeriodSearchOptions,
  PeriodSearchResult,
} from "@/lib/periodogram/period-search/period-search-types";
export interface PeriodAnalysisRequest {
  id: number;
  input: FluxInput;
  options: PeriodSearchOptions;
  captureStages?: boolean;
}
export type PeriodAnalysisResponse =
  | {
      id: number;
      result: PeriodSearchResult;
      provenance?: AstroExecutionProvenance;
      preprocessing?: readonly AstroExecutionProvenance[];
      trace?: PeriodAnalysisTrace;
    }
  | { id: number; error: string };
