import { ChevronDown, Search, Telescope } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { LoadArchiveProduct, SearchMethod, SearchRequests } from "./api";
import { productFields, readProductSearch, readTargetSearch, tesscutFields } from "./filters";
import type { FilterField } from "./filters";
import { SearchResults } from "./search-results";

const methods = [
  { method: "lightcurve", label: "Light curves", fields: productFields, read: readProductSearch },
  {
    method: "target-pixel-file",
    label: "Pixel files",
    fields: productFields,
    read: readProductSearch,
  },
  { method: "tesscut", label: "TESS cutouts", fields: tesscutFields, read: readTargetSearch },
] as const;

export function ArchiveSearch({ onLoad }: { onLoad: LoadArchiveProduct }) {
  return (
    <section aria-labelledby="archive-heading" className="min-w-0 rounded-xl border bg-card">
      <header className="flex items-center gap-3 px-4 pt-4 pb-3">
        <span className="grid size-8 shrink-0 place-items-center rounded-md bg-sidebar-accent text-primary">
          <Telescope aria-hidden="true" className="size-4" />
        </span>
        <div>
          <h2 id="archive-heading" className="text-sm leading-tight font-semibold">
            MAST archive
          </h2>
          <p className="mt-1 text-xs text-muted-foreground">Kepler, K2, and TESS</p>
        </div>
      </header>
      <Tabs defaultValue="lightcurve" activationMode="manual" className="gap-3 px-4 pb-4">
        <div className="border-b">
          <TabsList
            aria-label="Product type"
            variant="line"
            className="grid w-full grid-cols-3 group-data-horizontal/tabs:h-9"
          >
            {methods.map(({ method, label }) => (
              <TabsTrigger
                key={method}
                value={method}
                className="min-w-0 px-1 text-xs leading-tight whitespace-normal"
              >
                {label}
              </TabsTrigger>
            ))}
          </TabsList>
        </div>
        {methods.map(({ method, fields, read }) => (
          <TabsContent
            key={method}
            value={method}
            forceMount
            className="data-[state=inactive]:hidden"
          >
            <SearchPanel method={method} fields={fields} read={read} onLoad={onLoad} />
          </TabsContent>
        ))}
      </Tabs>
    </section>
  );
}

function SearchPanel<M extends SearchMethod>({
  method,
  fields,
  read,
  onLoad,
}: {
  method: M;
  fields: readonly FilterField[];
  read: (form: FormData) => SearchRequests[M];
  onLoad: LoadArchiveProduct;
}) {
  const [request, setRequest] = useState<SearchRequests[M] | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try {
      const next = read(new FormData(event.currentTarget));
      setFormError(null);
      setRequest(next);
    } catch (error) {
      setFormError(error instanceof Error ? error.message : "Check the search filters.");
    }
  }

  return (
    <>
      <form onSubmit={submit} className="space-y-3">
        <Field className="gap-2">
          <FieldLabel htmlFor={`${method}-target`}>Target</FieldLabel>
          <div className="flex gap-2">
            <Input
              id={`${method}-target`}
              name="target"
              required
              placeholder="e.g. Kepler-10"
              autoComplete="off"
              aria-describedby={`${method}-target-help`}
              className="h-9 min-w-0"
            />
            <Button type="submit" size="lg" className="gap-2">
              <Search aria-hidden="true" />
              Search
            </Button>
          </div>
          <FieldDescription id={`${method}-target-help`} className="text-xs">
            Object name, catalog ID, or coordinates.
          </FieldDescription>
        </Field>
        <details className="group rounded-lg border bg-card">
          <summary className="flex cursor-pointer list-none items-center justify-between rounded-lg px-3 py-2.5 font-medium outline-ring focus-visible:outline-2 [&::-webkit-details-marker]:hidden">
            Filters
            <ChevronDown
              aria-hidden="true"
              className="size-4 text-muted-foreground group-open:rotate-180"
            />
          </summary>
          <div className="grid grid-cols-1 gap-4 border-t p-3 sm:grid-cols-2">
            {fields.map(({ name, label, placeholder, wholeNumber, decimal }) => (
              <Field key={name} className="gap-1.5">
                <FieldLabel htmlFor={`${method}-${name}`}>{label}</FieldLabel>
                <Input
                  id={`${method}-${name}`}
                  name={name}
                  placeholder={placeholder}
                  type={wholeNumber || decimal ? "number" : "text"}
                  min={wholeNumber || decimal ? 0 : undefined}
                  step={decimal ? "any" : undefined}
                />
              </Field>
            ))}
            {fields.length > 1 ? (
              <p className="text-xs text-muted-foreground sm:col-span-2">
                Separate multiple missions, authors, or observation numbers with commas.
              </p>
            ) : null}
          </div>
        </details>
        {formError ? <FieldError>{formError}</FieldError> : null}
      </form>
      {request ? (
        <SearchResults
          key={JSON.stringify(request)}
          method={method}
          request={request}
          onLoad={onLoad}
        />
      ) : null}
    </>
  );
}
