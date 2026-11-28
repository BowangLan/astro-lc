import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { archiveSearchOptions } from "./api";
import type { SearchMethod, SearchProduct, SearchRequests, TargetSearch } from "./api";
import { DownloadDialog } from "./download-dialog";

const numberFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 4 });

export function SearchResults<M extends SearchMethod>({
  method,
  request,
}: {
  method: M;
  request: SearchRequests[M];
}) {
  const search = useQuery(archiveSearchOptions(method, request));
  const { target } = request;
  const label = typeof target === "object" ? `${target.ra}, ${target.dec}` : target;

  if (search.isPaused) {
    return (
      <p role="status" className="mt-6 text-muted-foreground">
        Waiting for a connection to search MAST…
      </p>
    );
  }

  if (search.isPending || search.isFetching) {
    return (
      <div className="mt-6 space-y-3">
        <p role="status" className="flex items-center gap-2 text-muted-foreground">
          <Spinner aria-hidden="true" className="motion-reduce:animate-none" />
          Searching MAST…
        </p>
        <div aria-hidden="true" className="space-y-3 rounded-lg border p-4">
          <Skeleton className="h-4 w-2/5" />
          <Skeleton className="h-8 w-full" />
          <Skeleton className="h-8 w-full" />
          <Skeleton className="h-8 w-full" />
        </div>
      </div>
    );
  }

  if (search.isError) {
    return (
      <div className="mt-6 space-y-3 rounded-lg border bg-card p-4">
        <p role="alert">{search.error.message}</p>
        <Button variant="outline" onClick={() => void search.refetch()}>
          Retry search
        </Button>
      </div>
    );
  }

  const { results } = search.data;

  if (results.length === 0) {
    return (
      <p role="status" className="mt-6 rounded-lg border bg-card p-4 wrap-anywhere">
        No products found for <strong>{label}</strong>. Check the target or try fewer filters.
      </p>
    );
  }

  return (
    <section aria-labelledby={`${method}-results`} className="mt-6 space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 id={`${method}-results`} className="font-heading text-base font-medium wrap-anywhere">
          Results for {label}
        </h2>
        <p role="status" className="text-xs text-muted-foreground">
          {results.length} {results.length === 1 ? "product" : "products"}
        </p>
      </div>
      <ProductTable products={results} method={method} request={request} />
    </section>
  );
}

function ProductTable({
  products,
  method,
  request,
}: {
  products: SearchProduct[];
  method: SearchMethod;
  request: TargetSearch;
}) {
  const [selection, setSelection] = useState<{
    product: SearchProduct;
    downloadId: string;
    trigger: HTMLButtonElement;
  } | null>(null);

  return (
    <div className="overflow-hidden rounded-lg border">
      <Table aria-label="Matching products">
        <TableHeader className="bg-card">
          <TableRow>
            <TableHead scope="col" className="pl-3">
              Target / product
            </TableHead>
            <TableHead scope="col">Mission</TableHead>
            <TableHead scope="col">Author</TableHead>
            <TableHead scope="col" className="text-right">
              Year
            </TableHead>
            <TableHead scope="col" className="text-right">
              Exposure (s)
            </TableHead>
            <TableHead scope="col" className="pr-3 text-right">
              Distance (arcsec)
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {products.map((product) => {
            const downloadId = product.download_id;
            const filename =
              product.product_filename === "TESScut"
                ? (product.description ?? product.product_filename)
                : (product.product_filename ?? product.description);
            return (
              <TableRow key={product.row_index}>
                <TableCell className="pl-3">
                  <div className="flex items-center gap-2">
                    {downloadId ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon-sm"
                        aria-haspopup="dialog"
                        aria-label={`Download ${filename ?? product.target_name ?? "FITS file"}`}
                        title="Download FITS file"
                        onClick={(event) => {
                          setSelection({ product, downloadId, trigger: event.currentTarget });
                        }}
                      >
                        <Download aria-hidden="true" />
                      </Button>
                    ) : null}
                    <div>
                      <span
                        className="block max-w-48 truncate font-medium"
                        title={product.target_name ?? undefined}
                      >
                        {product.target_name ?? "—"}
                      </span>
                      {filename ? (
                        <span
                          className="block max-w-48 truncate text-xs text-muted-foreground"
                          title={filename}
                        >
                          {filename}
                        </span>
                      ) : null}
                    </div>
                  </div>
                </TableCell>
                <TableCell>{product.mission ?? "—"}</TableCell>
                <TableCell>{product.author ?? "—"}</TableCell>
                <TableCell className="text-right tabular-nums">{product.year ?? "—"}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {formatNumber(product.exptime_seconds)}
                </TableCell>
                <TableCell className="pr-3 text-right tabular-nums">
                  {formatNumber(product.distance_arcseconds)}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      {selection ? (
        <DownloadDialog
          {...selection}
          method={method}
          request={request}
          onClose={() => setSelection(null)}
        />
      ) : null}
    </div>
  );
}

function formatNumber(value: number | null) {
  return value === null ? "—" : numberFormat.format(value);
}
