import type {
  FluxInput,
  PeriodSearchOptions,
  PeriodSearchResult,
} from "@/lib/periodogram/period-search/period-search-types";
export interface PeriodAnalysisRequest {
  id: number;
  input: FluxInput;
  options: PeriodSearchOptions;
}
export type PeriodAnalysisResponse =
  | { id: number; result: PeriodSearchResult }
  | { id: number; error: string };
