import { createRootRoute, Link, Outlet } from "@tanstack/react-router";
import { Button } from "@/components/ui/button";
import { TooltipProvider } from "@/components/ui/tooltip";

export const Route = createRootRoute({
  component: RootLayout,
  notFoundComponent: NotFound,
});

function RootLayout() {
  return (
    <TooltipProvider delayDuration={200}>
      <Outlet />
    </TooltipProvider>
  );
}

function NotFound() {
  return (
    <main className="space-y-4 p-6">
      <h1 className="font-heading text-4xl font-medium">Page not found</h1>
      <Button asChild variant="outline">
        <Link to="/">Back to studio</Link>
      </Button>
    </main>
  );
}
