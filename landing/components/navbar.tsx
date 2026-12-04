"use client";

import { useState } from "react";
import { ArrowUpRight, Menu, X } from "lucide-react";
import { DASHBOARD_URL } from "@/lib/config";

const NAV_LINKS = [
  { label: "Overview", href: "#overview" },
  { label: "Intelligence", href: "#geospatial" },
  { label: "Methodology", href: "#methodology" },
  { label: "About", href: "#about" },
] as const;

function EmberMark() {
  return (
    <svg
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <circle cx="12" cy="12" r="10.2" stroke="#3478F6" strokeWidth="1.4" strokeOpacity="0.35" />
      <path
        d="M12.4 3.4C12.4 3.4 17.2 7.8 17.2 12.6C17.2 16.0 14.7 18.8 11.4 19.6C12.0 18.4 12.2 17.2 11.9 16.1C11.4 14.8 10.3 13.8 10.3 13.8C10.3 13.8 9.6 15.1 8.8 15.7C7.8 14.7 7.2 13.4 7.2 12.0C7.2 8.9 9.7 6.1 12.4 3.4Z"
        fill="#3478F6"
      />
      <circle cx="12" cy="14.5" r="2.1" fill="#55B8FF" />
    </svg>
  );
}

export function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="fixed inset-x-0 top-3 z-50 px-4 sm:px-6">
      <div className="mx-auto max-w-7xl">
        <div className="ember-glass-elevated flex h-14 items-center justify-between rounded-2xl px-4 sm:px-5">
          <a
            href="#overview"
            className="flex items-center gap-2.5 text-[#0F172A] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#2563EB] rounded-lg"
          >
            <EmberMark />
            <span className="font-heading text-sm font-bold tracking-[0.14em] text-[#0F172A]">
              EMBER
            </span>
            <span className="hidden border-l border-[#0F172A]/15 pl-2.5 text-xs font-medium tracking-wide text-[#475569] lg:inline whitespace-nowrap">
              Wildfire Risk Intelligence
            </span>
          </a>

          <nav aria-label="Primary navigation" className="hidden items-center gap-6 md:flex">
            {NAV_LINKS.map((link) => (
              <a
                key={link.href}
                href={link.href}
                className="whitespace-nowrap text-sm font-medium text-[#334155] transition-colors hover:text-[#0F172A] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#2563EB] rounded"
              >
                {link.label}
              </a>
            ))}
          </nav>

          <div className="flex items-center gap-2.5 shrink-0">
            <a
              href={DASHBOARD_URL}
              className="hidden min-h-10 shrink-0 whitespace-nowrap items-center gap-1.5 rounded-xl bg-gradient-to-br from-[#2563EB] to-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.32),0_10px_24px_-8px_rgba(37,99,235,0.5)] transition hover:brightness-110 md:inline-flex"
            >
              Launch Dashboard
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>

            <button
              type="button"
              aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
              aria-expanded={mobileOpen}
              onClick={() => setMobileOpen((prev) => !prev)}
              className="inline-flex h-11 w-11 items-center justify-center rounded-xl border border-[#0F172A]/12 bg-white/70 text-[#0F172A] transition hover:bg-white md:hidden"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <nav
            aria-label="Mobile navigation"
            className="mt-2 flex flex-col gap-1 rounded-2xl border border-[#0F172A]/12 bg-white/95 p-3 shadow-xl backdrop-blur-2xl md:hidden"
          >
            {NAV_LINKS.map((link) => (
              <a
                key={link.href}
                href={link.href}
                onClick={() => setMobileOpen(false)}
                className="flex min-h-11 items-center rounded-xl px-3 text-sm font-medium text-[#1E293B] transition hover:bg-[#0F172A]/5"
              >
                {link.label}
              </a>
            ))}
            <a
              href={DASHBOARD_URL}
              onClick={() => setMobileOpen(false)}
              className="mt-1 flex min-h-11 items-center justify-center gap-2 rounded-xl bg-gradient-to-br from-[#2563EB] to-[#1D4ED8] px-4 text-sm font-semibold text-white"
            >
              Launch Dashboard
              <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </a>
          </nav>
        )}
      </div>
    </header>
  );
}
