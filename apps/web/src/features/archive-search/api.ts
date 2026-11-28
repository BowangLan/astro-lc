import { queryOptions } from "@tanstack/react-query";

/** The coordinate object in `target` represents a Lightkurve target passed as an Astropy `SkyCoord`. */
export type SearchTarget = string | number | { ra: number; dec: number };
type Exposure = "long" | "short" | "fast" | "ffi" | number;
type ObservationNumbers = number | number[];

/**
 * Target and sector parameters from Lightkurve.
 * @see {@link https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_tesscut.html | lightkurve.search_tesscut}
 */
export interface TargetSearch {
  target: SearchTarget;
  sector?: ObservationNumbers;
}

/**
 * Shared request parameters for Lightkurve's archived product searches.
 * @see {@link https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_lightcurve.html | lightkurve.search_lightcurve}
 * @see {@link https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_targetpixelfile.html | lightkurve.search_targetpixelfile}
 */
export interface ProductSearch extends TargetSearch {
  /** Arcseconds or a JSON representation of an angular Astropy `Quantity`. */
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

/**
 * API metadata selected from a Lightkurve table row. The API derives `row_index`
 * from row order and uses null for missing metadata.
 * @see {@link https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.table.html | lightkurve.SearchResult.table}
 */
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

/**
 * JSON projection of the Lightkurve result.
 * @see {@link https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.html | lightkurve.SearchResult}
 */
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
