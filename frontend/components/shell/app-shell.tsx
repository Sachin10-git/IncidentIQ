"use client";

import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { ApiHealthIndicator } from "./api-health-indicator";
import { SidebarNavigation } from "./sidebar-navigation";

const pageNames: Record<string, string> = {
  "/incidents": "Incidents",
  "/investigations/new": "New Investigation",
  "/evidence": "Evidence",
  "/evaluations": "Evaluation",
};

function currentPage(pathname: string) {
  if (pathname.startsWith("/incidents/")) return "Investigation";
  return pageNames[pathname] ?? "Workspace";
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const page = currentPage(pathname);

  return (
    <div id="incidentiq-app-shell" className="relative flex min-h-screen bg-canvas">
      <a
        href="#main-content"
        className="sr-only z-[60] rounded bg-surface px-3 py-2 text-ink focus:not-sr-only focus:fixed focus:left-3 focus:top-3"
      >
        Skip to content
      </a>
      <SidebarNavigation />

      <div className="flex min-h-screen min-w-0 flex-1 flex-col">
        <header className="flex min-h-16 items-center justify-between gap-4 border-b border-border bg-surface pl-16 pr-4 sm:pr-6 lg:pl-8 lg:pr-8">
          <nav aria-label="Breadcrumb" className="min-w-0">
            <ol className="flex list-none items-center gap-2 p-0 text-body">
              <li className="hidden text-muted sm:block">IncidentIQ</li>
              <li aria-hidden="true" className="hidden text-border-strong sm:block">
                /
              </li>
              <li aria-current="page" className="truncate font-semibold text-ink">
                {page}
              </li>
            </ol>
          </nav>
          <ApiHealthIndicator />
        </header>

        <div
          id="main-content"
          tabIndex={-1}
          className="mx-auto w-full max-w-content flex-1 px-4 py-6 outline-none sm:px-6 sm:py-8 lg:px-8"
        >
          {children}
        </div>
        <footer className="border-t border-border px-4 py-3 text-label text-muted sm:px-6 lg:px-8">
          <span>IncidentIQ</span>
          <span aria-hidden="true" className="px-2">·</span>
          <span>Incident Investigation Workbench</span>
        </footer>
      </div>
    </div>
  );
}
