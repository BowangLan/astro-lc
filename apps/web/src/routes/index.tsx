import { createFileRoute, useRouter } from "@tanstack/react-router";
import { Radio } from "lucide-react";
import { Button } from "@/components/ui/button";

export const Route = createFileRoute("/")({
  component: Overview,
  loader: async ({ abortController }) => {
    const response = await fetch("/hello", { signal: abortController.signal });

    if (!response.ok) {
      throw new Error(`GET /hello returned HTTP ${response.status}`);
    }

    const data: unknown = await response.json();

    if (
      typeof data !== "object" ||
      data === null ||
      !("message" in data) ||
      typeof data.message !== "string"
    ) {
      throw new Error("GET /hello returned an invalid response");
    }

    return data.message;
  },
  pendingMs: 150,
  pendingComponent: OverviewPending,
  errorComponent: OverviewError,
});

function Overview() {
  const message = Route.useLoaderData();

  return (
    <>
      <OverviewHeading />
      <section aria-labelledby="hello-heading" className="rounded-xl border bg-card p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 id="hello-heading" className="flex items-center gap-2.5 font-medium">
            <Radio aria-hidden="true" className="size-5 text-primary" />
            API response
          </h2>
          <code className="rounded-md bg-muted px-2.5 py-1 text-xs">GET /hello</code>
        </div>
        <p className="mt-4 border-t pt-4 text-sm text-muted-foreground">{message}</p>
      </section>
    </>
  );
}

function OverviewHeading() {
  return (
    <header className="mb-7 sm:mb-9">
      <h1 className="font-heading text-4xl leading-none tracking-tight sm:text-5xl">Overview</h1>
      <p className="mt-3 max-w-prose text-sm leading-relaxed text-muted-foreground">
        A workspace for astronomical light curves.
      </p>
    </header>
  );
}

function OverviewPending() {
  return (
    <>
      <OverviewHeading />
      <p role="status" className="text-sm text-muted-foreground">
        Waiting for the API…
      </p>
    </>
  );
}

function OverviewError() {
  const router = useRouter();

  return (
    <>
      <OverviewHeading />
      <div role="alert" className="space-y-3 rounded-xl border bg-card p-5 sm:p-6">
        <p className="text-sm">Could not load the response from GET /hello.</p>
        <Button variant="outline" onClick={() => void router.invalidate()}>
          Retry
        </Button>
      </div>
    </>
  );
}
