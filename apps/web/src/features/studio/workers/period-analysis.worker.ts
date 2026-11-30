import { searchPeriods } from "@/lib/periodogram/period-search/period-search";
import type { PeriodAnalysisRequest, PeriodAnalysisResponse } from "./period-analysis-protocol";

self.onmessage = ({ data }: MessageEvent<PeriodAnalysisRequest>) => {
  let response: PeriodAnalysisResponse;
  try {
    response = { id: data.id, result: searchPeriods(data.input, data.options) };
  } catch (error) {
    response = {
      id: data.id,
      error: error instanceof Error ? error.message : "Period search failed.",
    };
  }
  self.postMessage(response);
};
