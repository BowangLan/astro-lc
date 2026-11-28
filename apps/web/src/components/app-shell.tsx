import { Link } from "@tanstack/react-router";
import { ArrowUpRight, BookOpen, LayoutDashboard, Orbit } from "lucide-react";
import type { ReactNode } from "react";
import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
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
        <SidebarInset className="md:border">
          <header className="flex h-16 shrink-0 items-center px-4">
            <SidebarTrigger className="-ml-1" />
          </header>
          <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col px-4 pt-4 pb-10 sm:px-10 sm:pt-10 sm:pb-16">
            {children}
          </div>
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
    <Sidebar variant="inset" collapsible="icon">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild size="lg" tooltip="Astro LC">
              <Link to="/" className="gap-3" onClick={closeMobileSidebar}>
                <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-sidebar-primary text-sidebar-primary-foreground">
                  <Orbit aria-hidden="true" className="size-5" />
                </span>
                <span className="font-semibold">Astro LC</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupContent>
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
              </SidebarMenu>
            </nav>
          </SidebarGroupContent>
        </SidebarGroup>
        <SidebarGroup className="mt-auto">
          <SidebarGroupContent>
            <nav aria-label="Resources">
              <SidebarMenu>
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
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
    </Sidebar>
  );
}
