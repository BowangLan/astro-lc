import { Link } from "@tanstack/react-router";
import { ArrowUpRight, BookOpen, LayoutDashboard, Orbit } from "lucide-react";
import type { ReactNode } from "react";
import {
  Sidebar,
  SidebarContent,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarTrigger,
  useSidebar,
} from "@/components/ui/sidebar";
import { TooltipProvider } from "@/components/ui/tooltip";
import { useShellStore } from "@/lib/shell-store";

export function AppShell({ children }: { children: ReactNode }) {
  const sidebarOpen = useShellStore((state) => state.sidebarOpen);
  const setSidebarOpen = useShellStore((state) => state.setSidebarOpen);

  return (
    <TooltipProvider delayDuration={200}>
      <SidebarProvider open={sidebarOpen} onOpenChange={setSidebarOpen}>
        <AppSidebar />
        <SidebarInset>
          <header className="flex h-16 shrink-0 items-center border-b px-4 sm:px-6">
            <SidebarTrigger />
          </header>
          <div className="mx-auto w-full max-w-4xl px-5 py-10 sm:px-10 sm:py-16">{children}</div>
        </SidebarInset>
      </SidebarProvider>
    </TooltipProvider>
  );
}

function AppSidebar() {
  const { setOpenMobile } = useSidebar();

  function closeMobileSidebar() {
    setOpenMobile(false);
  }

  return (
    <Sidebar collapsible="icon">
      <SidebarHeader className="justify-center border-b px-2 py-3">
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild size="lg" tooltip="Astro LC">
              <Link to="/" className="gap-3" onClick={closeMobileSidebar}>
                <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-primary text-primary-foreground">
                  <Orbit aria-hidden="true" className="size-5" />
                </span>
                <span className="font-semibold">Astro LC</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>
      <SidebarContent className="px-2 py-3">
        <nav aria-label="Main navigation">
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton
                asChild
                tooltip="Overview"
                className="aria-[current=page]:bg-sidebar-accent aria-[current=page]:font-medium aria-[current=page]:text-sidebar-accent-foreground"
              >
                <Link to="/" activeOptions={{ exact: true }} onClick={closeMobileSidebar}>
                  <LayoutDashboard aria-hidden="true" />
                  <span>Overview</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
            <SidebarMenuItem>
              <SidebarMenuButton asChild tooltip="API reference">
                <a href="/docs" target="_blank" rel="noreferrer">
                  <BookOpen aria-hidden="true" />
                  <span>API reference</span>
                  <ArrowUpRight aria-hidden="true" className="ml-auto opacity-60" />
                  <span className="sr-only">(opens in a new tab)</span>
                </a>
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        </nav>
      </SidebarContent>
    </Sidebar>
  );
}
