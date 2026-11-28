import { queryOptions } from "@tanstack/react-query";

export type SearchTarget = string | number | { ra: number; dec: number };
type Exposure = "long" | "short" | "fast" | "ffi" | number;
type ObservationNumbers = number | number[];

export interface TargetSearch {
  target: SearchTarget;
  sector?: ObservationNumbers;
}

export interface ProductSearch extends TargetSearch {
  radius?: number | { value: number; unit: string };
  exptime?: Exposure;
  cadence?: Exposure;
  mission?: string | string[];
  author?: string | string[];
  quarter?: ObservationNumbers;
  month?: ObservationNumbers;
  campaign?: ObservationNumbers;
  limit?: number;
}

export interface SearchRequests {
  lightcurve: ProductSearch;
  "target-pixel-file": ProductSearch;
  tesscut: TargetSearch;
}

export type SearchMethod = keyof SearchRequests;

export interface SearchProduct {
  row_index: number;
  target_name: string | null;
  mission: string | null;
  author: string | null;
  year: number | null;
  exptime_seconds: number | null;
  distance_arcseconds: number | null;
  product_filename: string | null;
  description: string | null;
  data_uri: string | null;
  obs_id: string | null;
  sequence_number: number | null;
}

interface SearchResponse {
  results: SearchProduct[];
}

export function archiveSearchOptions<M extends SearchMethod>(
  method: M,
  request: SearchRequests[M],
) {
  return queryOptions({
    queryKey: ["archive-search", method, request] as const,
    queryFn: async ({ signal }): Promise<SearchResponse> => {
      let response: Response;

      try {
        response = await fetch(`/api/search/${method}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request),
          signal,
        });
      } catch (error) {
        if (signal.aborted) throw error;
        throw new Error("Could not reach the search service. Try again.");
      }

      if (!response.ok) {
        const body: { detail?: unknown } | null = await response.json().catch(() => null);
        const message = typeof body?.detail === "string" ? body.detail : undefined;

        if (response.status === 422 && Array.isArray(body?.detail)) {
          const issue = body.detail[0];
          if (typeof issue?.msg === "string" && Array.isArray(issue.loc)) {
            const field = issue.loc.slice(1).join(".");
            throw new Error(field ? `Check ${field}. ${issue.msg}` : issue.msg);
          }
        }

        throw new Error(message ?? "Search failed. Try again.");
      }

      const data: SearchResponse | null = await response.json().catch(() => null);
      if (!Array.isArray(data?.results)) {
        throw new Error("The search service returned an invalid response. Try again.");
      }
      return data;
    },
    staleTime: 5 * 60_000,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    retry: false,
  });
}
