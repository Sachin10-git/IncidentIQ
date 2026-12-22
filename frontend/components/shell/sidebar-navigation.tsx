"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { BrandMark, ShellIcon } from "./icons";

const destinations = [
  { href: "/incidents", label: "Incidents", icon: "incidents" },
  { href: "/investigations/new", label: "New Investigation", icon: "new" },
  { href: "/evidence", label: "Evidence", icon: "evidence" },
  { href: "/evaluations", label: "Evaluation", icon: "evaluation" },
] as const;

export function SidebarNavigation() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [isDesktop, setIsDesktop] = useState(false);
  const panelRef = useRef<HTMLElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const media = window.matchMedia("(min-width: 1024px)");
    const updateViewport = () => {
      setIsDesktop(media.matches);
      if (media.matches) setMobileOpen(false);
    };
    updateViewport();
    media.addEventListener("change", updateViewport);
    return () => media.removeEventListener("change", updateViewport);
  }, []);

  useEffect(() => {
    if (mobileOpen && !isDesktop) {
      panelRef.current?.querySelector<HTMLElement>("a")?.focus();
    }
  }, [mobileOpen, isDesktop]);

  const closeMobileNavigation = () => {
    setMobileOpen(false);
    if (!isDesktop) toggleRef.current?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeMobileNavigation();
      return;
    }
    if (event.key !== "Tab" || isDesktop) return;

    const items = panelRef.current?.querySelectorAll<HTMLElement>(
      'a[href], button:not([disabled])',
    );
    if (!items?.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  const isCurrent = (href: string) =>
    pathname === href ||
    (href === "/incidents" && pathname.startsWith("/incidents/")) ||
    (href !== "/incidents" && pathname.startsWith(`${href}/`));

  return (
    <>
      <button
        ref={toggleRef}
        type="button"
        aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
        aria-expanded={mobileOpen}
        aria-controls="incidentiq-primary-navigation"
        onClick={() => setMobileOpen((open) => !open)}
        className="iiq-interactive absolute left-3 top-3 z-30 inline-flex h-11 w-11 items-center justify-center rounded border border-border bg-surface text-ink hover:bg-canvas focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal lg:hidden"
      >
        <ShellIcon name={mobileOpen ? "close" : "menu"} />
      </button>

      <button
        type="button"
        tabIndex={mobileOpen && !isDesktop ? 0 : -1}
        aria-label="Close navigation menu"
        onClick={closeMobileNavigation}
        className={`fixed inset-0 z-40 bg-overlay transition-opacity duration-standard lg:hidden ${
          mobileOpen && !isDesktop ? "visible opacity-100" : "invisible opacity-0"
        }`}
      />

      <aside
        id="incidentiq-primary-navigation"
        ref={panelRef}
        aria-label="Primary navigation"
        aria-modal={!isDesktop && mobileOpen ? true : undefined}
        role={!isDesktop && mobileOpen ? "dialog" : "complementary"}
        onKeyDown={handleKeyDown}
        className={`fixed inset-y-0 left-0 z-50 flex w-[17rem] flex-col border-r border-border bg-surface shadow-xl transition-transform duration-standard ease-iiq lg:static lg:z-auto lg:w-60 lg:translate-x-0 lg:shadow-none ${
          mobileOpen && !isDesktop ? "visible translate-x-0" : "-translate-x-full invisible lg:visible"
        }`}
      >
        <Link
          href="/incidents"
          onClick={closeMobileNavigation}
          className="flex min-h-20 items-center gap-3 border-b border-border px-5 text-ink no-underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-signal"
        >
          <BrandMark />
          <span className="min-w-0">
            <span className="block text-lg font-semibold leading-tight tracking-tight">
              IncidentIQ
            </span>
            <span className="mt-1 block text-[0.625rem] font-semibold uppercase leading-tight tracking-[0.12em] text-muted">
              Investigation Workbench
            </span>
          </span>
        </Link>

        <button
          type="button"
          aria-label="Close navigation menu"
          onClick={closeMobileNavigation}
          className="iiq-interactive absolute right-3 top-4 inline-flex h-11 w-11 items-center justify-center rounded text-muted hover:bg-canvas hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal lg:hidden"
        >
          <ShellIcon name="close" className="h-4 w-4" />
        </button>

        <nav aria-label="Workspace" className="flex-1 px-3 py-5">
          <p className="px-3 pb-2 text-[0.6875rem] font-semibold uppercase tracking-[0.12em] text-muted-subtle">
            Workspace
          </p>
          <ul className="grid list-none gap-1 p-0">
            {destinations.map((item) => {
              const active = isCurrent(item.href);
              return (
                <li key={item.href}>
                  <Link
                    href={item.href}
                    aria-current={active ? "page" : undefined}
                    onClick={closeMobileNavigation}
                    className={`iiq-interactive relative flex min-h-11 items-center gap-3 rounded px-3 text-body font-medium no-underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal ${
                      active
                        ? "bg-signal-subtle text-signal-hover before:absolute before:inset-y-2 before:left-0 before:w-[3px] before:rounded-pill before:bg-signal"
                        : "text-muted hover:bg-canvas hover:text-ink"
                    }`}
                  >
                    <ShellIcon name={item.icon} className="h-[1.125rem] w-[1.125rem] shrink-0" />
                    <span>{item.label}</span>
                  </Link>
                </li>
              );
            })}
          </ul>
        </nav>

        <div className="border-t border-border px-5 py-4">
          <p className="text-label font-medium text-muted">Evidence first. Conclusions traceable.</p>
        </div>
      </aside>
    </>
  );
}
