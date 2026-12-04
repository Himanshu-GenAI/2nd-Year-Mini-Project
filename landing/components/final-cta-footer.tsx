import { ArrowUpRight, Flame, GitBranch } from "lucide-react";
import { DASHBOARD_ROUTES, DASHBOARD_URL, REPOSITORY_URL } from "@/lib/config";

export function FinalCtaAndFooter() {
  return (
    <>
      {/* Section 7 — Final CTA */}
      <section className="relative mx-auto max-w-7xl px-6 py-20 sm:px-8 lg:py-28 border-t border-[#0F172A]/10">
        <div className="ember-glass-elevated relative overflow-hidden rounded-[2rem] px-7 py-14 text-center sm:px-14 sm:py-20">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_60%_55%_at_50%_0%,rgba(52,120,246,0.12),transparent_70%)]"
          />
          <p className="relative font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[#2563EB]">
            Operational Readiness
          </p>
          <h2 className="font-heading relative mt-4 text-3xl font-semibold tracking-tight text-[#0F172A] sm:text-5xl">
            Understand the risk.
            <br />
            Explore the intelligence.
          </h2>
          <p className="relative mx-auto mt-4 max-w-xl text-base text-[#475569] sm:text-lg">
            Explore the EMBER wildfire intelligence dashboard.
          </p>
          <div className="relative mt-9 flex flex-wrap items-center justify-center gap-4">
            <a
              href={DASHBOARD_URL}
              className="inline-flex min-h-12 items-center gap-2.5 rounded-xl bg-gradient-to-br from-[#2563EB] to-[#1D4ED8] px-7 py-3.5 text-sm font-semibold text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.34),0_14px_34px_-10px_rgba(37,99,235,0.5)] transition hover:brightness-110"
            >
              Launch EMBER Dashboard
              <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </a>
            <a
              href="#overview"
              className="inline-flex min-h-12 items-center rounded-xl border border-[#0F172A]/14 bg-white/80 px-6 py-3.5 text-sm font-medium text-[#0F172A] transition hover:bg-white"
            >
              Back to top
            </a>
          </div>
        </div>
      </section>

      {/* Section 8 — Footer */}
      <footer
        id="about"
        className="scroll-mt-24 border-t border-[#0F172A]/10 bg-white/75 py-14 text-sm text-[#475569] backdrop-blur-md"
      >
        <div className="mx-auto grid max-w-7xl grid-cols-1 gap-10 px-6 sm:px-8 md:grid-cols-12">
          <div className="md:col-span-5">
            <div className="flex items-center gap-2.5 text-[#0F172A]">
              <Flame className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
              <span className="font-heading text-base font-bold tracking-[0.14em]">EMBER</span>
            </div>
            <p className="mt-3 max-w-sm leading-relaxed text-[#475569]">
              Wildfire Risk Early Warning &amp; Forecasting System combining satellite fire history,
              daily meteorology, calibrated XGBoost inference, and TreeSHAP explainability across
              1,167 Indian grid sectors.
            </p>
            <p className="mt-4 font-mono text-xs text-[#64748B]">
              Dashboard destination configured via NEXT_PUBLIC_DASHBOARD_URL
            </p>
          </div>

          <div className="md:col-span-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
              Navigation
            </h3>
            <ul className="mt-3 space-y-2.5">
              <li>
                <a href="#overview" className="hover:text-[#0F172A] transition-colors">
                  Overview
                </a>
              </li>
              <li>
                <a href="#capabilities" className="hover:text-[#0F172A] transition-colors">
                  Capabilities
                </a>
              </li>
              <li>
                <a href="#geospatial" className="hover:text-[#0F172A] transition-colors">
                  Intelligence
                </a>
              </li>
              <li>
                <a href="#methodology" className="hover:text-[#0F172A] transition-colors">
                  Methodology
                </a>
              </li>
            </ul>
          </div>

          <div className="md:col-span-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
              Data &amp; Technology
            </h3>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed">
              <li>NASA FIRMS MODIS Collection 6.1</li>
              <li>Open-Meteo Historical &amp; Forecast API</li>
              <li>XGBoost + TreeSHAP Explainability</li>
              <li>FastAPI Microservice + Streamlit Workspace</li>
            </ul>
          </div>

          <div className="md:col-span-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#0F172A]">
              Live Workspaces
            </h3>
            <ul className="mt-3 space-y-2">
              <li>
                <a
                  href={DASHBOARD_URL}
                  className="inline-flex items-center gap-1.5 font-medium text-[#2563EB] hover:text-[#1D4ED8] transition-colors"
                >
                  Open Dashboard
                  <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              </li>
              <li>
                <a href={DASHBOARD_ROUTES.geospatial} className="hover:text-[#0F172A] transition-colors">
                  Geospatial Map
                </a>
              </li>
              <li>
                <a href={DASHBOARD_ROUTES.riskAnalytics} className="hover:text-[#0F172A] transition-colors">
                  Risk Analytics
                </a>
              </li>
              <li>
                <a href={DASHBOARD_ROUTES.modelIntelligence} className="hover:text-[#0F172A] transition-colors">
                  Model Intelligence
                </a>
              </li>
              <li>
                <a href={DASHBOARD_ROUTES.reports} className="hover:text-[#0F172A] transition-colors">
                  Reports
                </a>
              </li>
              <li>
                <a
                  href={REPOSITORY_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 hover:text-[#0F172A] transition-colors"
                >
                  <GitBranch className="h-3.5 w-3.5" aria-hidden="true" />
                  GitHub
                </a>
              </li>
            </ul>
          </div>
        </div>
      </footer>
    </>
  );
}
