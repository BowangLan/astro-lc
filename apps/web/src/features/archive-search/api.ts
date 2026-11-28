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
  download_id: string | null;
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

export type LoadArchiveProduct = (
  file: File,
  product: SearchProduct,
  signal: AbortSignal,
  historyId: string,
) => Promise<void>;

/**
 * JSON projection of the Lightkurve result.
 * @see {@link https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.html | lightkurve.SearchResult}
 */
interface SearchResponse {
  results: SearchProduct[];
}

/**
 * Selects a MAST search result to download. TESSCut tuples are [height, width] in pixels.
 */
export type DownloadRequest =
  | { method: "lightcurve" | "target-pixel-file"; search: ProductSearch; download_id: string }
  | {
      method: "tesscut";
      search: TargetSearch;
      download_id: string;
      cutout_size?: number | [height: number, width: number];
    };

async function archiveError(response: Response, fallback: string) {
  const body: { detail?: unknown } | null = await response.json().catch(() => null);
  if (response.status === 422 && Array.isArray(body?.detail)) {
    const issue = body.detail[0];
    if (typeof issue?.msg === "string" && Array.isArray(issue.loc)) {
      const field = issue.loc.slice(1).join(".");
      return new Error(field ? `Check ${field}. ${issue.msg}` : issue.msg);
    }
  }
  return new Error(typeof body?.detail === "string" ? body.detail : fallback);
}

export async function downloadArchiveProduct(request: DownloadRequest, signal: AbortSignal) {
  const response = await fetch("/api/search/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  if (!response.ok) {
    throw await archiveError(response, "Download failed. Try again.");
  }

  const contentType = response.headers.get("Content-Type");
  if (contentType !== "application/fits" && contentType !== "application/gzip") {
    throw new Error("The search service did not return a FITS file.");
  }
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const encoded = /filename\*=utf-8''([^;]+)/i.exec(disposition)?.[1];
  const filename = encoded
    ? decodeURIComponent(encoded)
    : (/filename="([^"]+)"/i.exec(disposition)?.[1] ?? "product.fits");
  const blob = await response.blob();
  signal.throwIfAborted();
  return new File([blob], filename, { type: blob.type });
}

export function saveFitsFile(file: File) {
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = file.name;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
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
        throw await archiveError(response, "Search failed. Try again.");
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
