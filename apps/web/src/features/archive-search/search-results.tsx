import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import { archiveSearchOptions } from "./api";
import type {
  LoadArchiveProduct,
  SearchMethod,
  SearchProduct,
  SearchRequests,
  TargetSearch,
} from "./api";
import { DownloadDialog } from "./download-dialog";

const numberFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 4 });

export function SearchResults<M extends SearchMethod>({
  method,
  request,
  onLoad,
  onLoaded,
}: {
  method: M;
  request: SearchRequests[M];
  onLoad: LoadArchiveProduct;
  onLoaded: () => void;
}) {
  const search = useQuery(archiveSearchOptions(method, request));
  const { target } = request;
  const label = typeof target === "object" ? `${target.ra}, ${target.dec}` : target;

  if (search.isPaused) {
    return (
      <p role="status" className="mt-4 text-sm text-muted-foreground">
        Waiting for a connection to search MAST…
      </p>
    );
  }

  if (search.isPending) {
    return (
      <div className="mt-4 space-y-2">
        <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
          <Spinner aria-hidden="true" className="motion-reduce:animate-none" />
          Searching MAST…
        </p>
        <Skeleton aria-hidden="true" className="h-12 w-full" />
      </div>
    );
  }

  if (search.isError) {
    return (
      <div className="mt-4 space-y-2 border-t pt-3 text-sm">
        <p role="alert">{search.error.message}</p>
        <Button variant="outline" onClick={() => void search.refetch()}>
          Retry Search
        </Button>
      </div>
    );
  }

  const { results } = search.data;

  if (results.length === 0) {
    return (
      <p role="status" className="mt-4 border-t pt-3 text-sm wrap-anywhere">
        No products found for <strong>{label}</strong>. Check the target or try fewer filters.
      </p>
    );
  }

  return (
    <section aria-labelledby={`${method}-results`} className="mt-4 space-y-2 border-t pt-3">
      <div className="flex items-baseline justify-between gap-2">
        <h3 id={`${method}-results`} className="text-xs font-semibold wrap-anywhere">
          Results for {label}
        </h3>
        <p role="status" className="shrink-0 text-xs text-muted-foreground">
          {results.length} {results.length === 1 ? "product" : "products"}
        </p>
      </div>
      <ProductList
        products={results}
        method={method}
        request={request}
        onLoad={onLoad}
        onLoaded={onLoaded}
      />
    </section>
  );
}

function ProductList({
  products,
  method,
  request,
  onLoad,
  onLoaded,
}: {
  products: SearchProduct[];
  method: SearchMethod;
  request: TargetSearch;
  onLoad: LoadArchiveProduct;
  onLoaded: () => void;
}) {
  const [selection, setSelection] = useState<{
    product: SearchProduct;
    downloadId: string;
    trigger: HTMLButtonElement;
  } | null>(null);

  return (
    <>
      <ul
        aria-label="Matching products"
        className="max-h-[min(18rem,36dvh)] divide-y overflow-y-auto"
      >
        {products.map((product) => {
          const downloadId = product.download_id;
          const filename =
            product.product_filename === "TESScut"
              ? product.description
              : (product.product_filename ?? product.description);
          const details = [
            product.mission && String(request.target) !== product.target_name
              ? product.target_name
              : null,
            product.author,
            product.year,
            product.exptime_seconds === null
              ? null
              : `${numberFormat.format(product.exptime_seconds)} s`,
            product.distance_arcseconds === null
              ? null
              : `${numberFormat.format(product.distance_arcseconds)}″`,
          ]
            .filter((value) => value !== null)
            .join(" · ");
          return (
            <li key={product.row_index} className="flex items-start gap-2 px-1 py-2.5">
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium wrap-anywhere">
                  {product.mission ?? product.target_name ?? "Archive product"}
                </p>
                {details ? <p className="text-xs text-muted-foreground">{details}</p> : null}
                {filename ? (
                  <p
                    title={filename}
                    className="mt-1 truncate font-mono text-[0.6875rem] text-muted-foreground"
                  >
                    {filename}
                  </p>
                ) : null}
              </div>
              {downloadId ? (
                <Button
                  type="button"
                  variant="outline"
                  size="icon-sm"
                  aria-haspopup="dialog"
                  aria-label={`Download ${filename ?? product.target_name ?? "FITS file"}`}
                  title="Download FITS File"
                  onClick={(event) => {
                    setSelection({ product, downloadId, trigger: event.currentTarget });
                  }}
                >
                  <Download aria-hidden="true" />
                </Button>
              ) : null}
            </li>
          );
        })}
      </ul>
      {selection ? (
        <DownloadDialog
          {...selection}
          method={method}
          request={request}
          onLoad={onLoad}
          onClose={(loaded) => {
            setSelection(null);
            if (loaded) onLoaded();
          }}
        />
      ) : null}
    </>
  );
}
