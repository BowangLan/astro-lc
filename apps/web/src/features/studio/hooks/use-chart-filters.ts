import { useState } from "react";
import { emptyChartFilters } from "../model/chart-data";
import type { ChartFilters } from "../model/chart-data";

/** View-only state belongs to each chart; changing axis meaning resets both bounds. */
export function useChartFilters(scope: string) {
  const [state, setState] = useState(() => ({ scope, filters: emptyChartFilters }));
  const filters = state.scope === scope ? state.filters : emptyChartFilters;
  if (state.scope !== scope) setState({ scope, filters });
  return {
    filters,
    setFilters: (next: ChartFilters) => setState({ scope, filters: next }),
  };
}
