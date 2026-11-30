import type { AstroExecutionProvenance } from "@/lib/astro/engine/astro-engine-types";
import type { FluxInput } from "../../../lib/lightcurve/light-curve-data";
import type {
  PeriodSearchOptions,
  PeriodSearchResult,
} from "@/lib/periodogram/period-search/period-search-types";
export interface PeriodAnalysisRequest {
  id: number;
  input: FluxInput;
  options: PeriodSearchOptions;
}
export type PeriodAnalysisResponse =
  | {
      id: number;
      result: PeriodSearchResult;
      provenance?: AstroExecutionProvenance;
      preprocessing?: readonly AstroExecutionProvenance[];
    }
  | { id: number; error: string };
