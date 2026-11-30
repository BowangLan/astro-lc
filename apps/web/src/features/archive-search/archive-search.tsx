import { ChevronDown, Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { LoadArchiveProduct, SearchMethod, SearchRequests } from "./api";
import { ArchiveSearchContext } from "./archive-search-context";
import { productFields, readProductSearch, readTargetSearch, tesscutFields } from "./filters";
import type { FilterField } from "./filters";
import { SearchResults } from "./search-results";

const methods = [
  { method: "lightcurve", label: "Light Curves", fields: productFields, read: readProductSearch },
  {
    method: "target-pixel-file",
    label: "Pixel Files",
    fields: productFields,
    read: readProductSearch,
  },
  { method: "tesscut", label: "TESS Cutouts", fields: tesscutFields, read: readTargetSearch },
] as const;

interface SubmittedSearch {
  request: SearchRequests[SearchMethod];
  values: Record<string, string>;
}

export function ArchiveSearch({ onLoad }: { onLoad: LoadArchiveProduct }) {
  const [open, setOpen] = useState(false);
  const [method, setMethod] = useState("lightcurve");
  const [searches, setSearches] = useState<Partial<Record<SearchMethod, SubmittedSearch>>>({});
  const contextValue = useMemo(() => ({ onLoad, onLoaded: () => setOpen(false) }), [onLoad]);

  return (
    <ArchiveSearchContext.Provider value={contextValue}>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogTrigger asChild>
          <Button type="button" variant="outline" size="sm">
            <Search aria-hidden="true" />
            Search MAST
          </Button>
        </DialogTrigger>
        <DialogContent
          aria-describedby={undefined}
          className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-xl"
        >
          <DialogTitle className="text-sm text-muted-foreground">MAST Archive</DialogTitle>
          <Tabs
            value={method}
            onValueChange={setMethod}
            activationMode="manual"
            className="min-w-0 gap-3"
          >
            <div className="border-b">
              <TabsList
                aria-label="Product type"
                variant="line"
                className="grid w-full grid-cols-3 group-data-horizontal/tabs:h-9"
              >
                {methods.map(({ method, label }) => (
                  <TabsTrigger key={method} value={method} className="min-w-0 px-1 text-xs">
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
                className="min-w-0 data-[state=inactive]:hidden"
              >
                <SearchPanel
                  method={method}
                  fields={fields}
                  read={read}
                  search={searches[method]}
                  onSearch={(search) =>
                    setSearches((previous) => ({ ...previous, [method]: search }))
                  }
                />
              </TabsContent>
            ))}
          </Tabs>
        </DialogContent>
      </Dialog>
    </ArchiveSearchContext.Provider>
  );
}

function SearchPanel<M extends SearchMethod>({
  method,
  fields,
  read,
  search,
  onSearch,
}: {
  method: M;
  fields: readonly FilterField[];
  read: (form: FormData) => SearchRequests[M];
  search?: SubmittedSearch;
  onSearch: (search: SubmittedSearch) => void;
}) {
  const [formError, setFormError] = useState<string | null>(null);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try {
      const form = new FormData(event.currentTarget);
      const request = read(form);
      setFormError(null);
      onSearch({
        request,
        values: Object.fromEntries([...form].map(([name, value]) => [name, String(value)])),
      });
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
              defaultValue={search?.values.target}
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
        <details className="group border-y">
          <summary className="flex cursor-pointer list-none items-center justify-between py-2 text-xs font-medium text-muted-foreground outline-ring focus-visible:outline-2 [&::-webkit-details-marker]:hidden">
            Filters
            <ChevronDown
              aria-hidden="true"
              className="size-4 text-muted-foreground group-open:rotate-180"
            />
          </summary>
          <div className="grid grid-cols-2 gap-3 border-t py-3 sm:grid-cols-3">
            {fields.map(({ name, label, placeholder, wholeNumber, decimal }) => (
              <Field key={name} className="gap-1.5">
                <FieldLabel htmlFor={`${method}-${name}`}>{label}</FieldLabel>
                <Input
                  id={`${method}-${name}`}
                  name={name}
                  defaultValue={search?.values[name]}
                  placeholder={placeholder}
                  type={wholeNumber || decimal ? "number" : "text"}
                  min={wholeNumber || decimal ? 0 : undefined}
                  step={decimal ? "any" : undefined}
                />
              </Field>
            ))}
            {fields.length > 1 ? (
              <p className="col-span-full text-xs text-muted-foreground">
                Separate multiple missions, authors, or observation numbers with commas.
              </p>
            ) : null}
          </div>
        </details>
        {formError ? <FieldError>{formError}</FieldError> : null}
      </form>
      {search ? (
        <SearchResults
          key={JSON.stringify(search.request)}
          method={method}
          request={search.request}
        />
      ) : null}
    </>
  );
}
