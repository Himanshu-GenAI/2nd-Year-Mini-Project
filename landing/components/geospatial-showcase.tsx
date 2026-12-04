"use client";

import { useState } from "react";
import { ArrowUpRight, Layers, MapPin, SlidersHorizontal } from "lucide-react";
import { DASHBOARD_ROUTES, EMBER_METRICS, FROZEN_RISK_TIERS } from "@/lib/config";

const SHOWCASE_VIEWS = [
  {
    id: "overview",
    label: "National Hazard Map",
    subtitle: "Overview workspace · 1,167 India cells · Situational Brief",
    route: DASHBOARD_ROUTES.overview,
    image: "/images/ember-overview-light.png",
    alt: "EMBER Light Liquid Glass Overview dashboard displaying 0.5-degree India wildfire risk choropleth",
    note: "Shows calibrated 48-hour ignition tiers alongside priority grid coordinates and environmental summaries.",
  },
  {
    id: "inspector",
    label: "Cell Inspector + Live API",
    subtitle: "Geospatial Intelligence · /predict + /explain workbench",
    route: DASHBOARD_ROUTES.geospatial,
    image: "/images/ember-geospatial-light.png",
    alt: "EMBER Light Liquid Glass Geospatial Intelligence view with filter bar, CartoDB Positron map, and Cell Inspector",
    note: "Inspect local weather bounds, Keetch-Byram Drought Index (0–800), and real-time TreeSHAP attributions per cell.",
  },
  {
    id: "analytics",
    label: "Historical & Climate Analytics",
    subtitle: "Risk Analytics · FIRMS detections & seasonal profiles",
    route: DASHBOARD_ROUTES.riskAnalytics,
    image: "/images/ember-analytics-light.png",
    alt: "EMBER Light Liquid Glass Risk Analytics view displaying MODIS FIRMS detections and seasonal ignition rates",
    note: "Tracks 834,958 filtered MODIS C6.1 fire detections (2015–2025) and seasonal Recall@10% dynamics.",
  },
] as const;

export function GeospatialShowcase() {
  const [activeId, setActiveId] = useState<(typeof SHOWCASE_VIEWS)[number]["id"]>("inspector");
  const active = SHOWCASE_VIEWS.find((v) => v.id === activeId) ?? SHOWCASE_VIEWS[0];

  return (
    <section
      id="geospatial"
      className="relative mx-auto max-w-7xl scroll-mt-24 px-6 py-24 sm:px-8 lg:py-32 border-t border-[#0F172A]/10"
    >
      <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl">
          <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[#2563EB]">
            Geospatial Showcase
          </p>
          <h2 className="font-heading mt-3 text-3xl font-semibold tracking-tight text-[#0F172A] sm:text-5xl">
            Spatial risk across every 0.5° sector.
          </h2>
          <p className="mt-4 text-base leading-relaxed text-[#475569] sm:text-lg">
            Direct captures from the live EMBER Streamlit application showing{" "}
            {EMBER_METRICS.monitoredCells.toLocaleString()} validated monitoring cells across India,
            frozen percentile risk thresholds, and environmental context.
          </p>
        </div>

        <a
          href={active.route}
          className="inline-flex min-h-11 w-fit items-center gap-2 rounded-xl border border-[#0F172A]/14 bg-white/80 px-5 py-2.5 text-sm font-medium text-[#0F172A] shadow-sm transition hover:border-[#2563EB]/45 hover:bg-white"
        >
          Open {active.label}
          <ArrowUpRight className="h-4 w-4 text-[#2563EB]" aria-hidden="true" />
        </a>
      </div>

      {/* View selector pills */}
      <div
        role="tablist"
        aria-label="Geospatial dashboard views"
        className="mt-10 inline-flex flex-wrap gap-2 rounded-2xl border border-[#0F172A]/10 bg-white/70 p-1.5 backdrop-blur-md"
      >
        {SHOWCASE_VIEWS.map((view) => {
          const isSelected = view.id === active.id;
          return (
            <button
              key={view.id}
              type="button"
              role="tab"
              aria-selected={isSelected}
              onClick={() => setActiveId(view.id)}
              className={`min-h-11 rounded-xl px-4 py-2 text-xs font-semibold tracking-wide transition sm:text-sm ${
                isSelected
                  ? "bg-gradient-to-br from-[#2563EB] to-[#1D4ED8] text-white shadow-[0_8px_20px_-8px_rgba(37,99,235,0.55)]"
                  : "text-[#475569] hover:bg-[#0F172A]/5 hover:text-[#0F172A]"
              }`}
            >
              {view.label}
            </button>
          );
        })}
      </div>

      {/* Framed showcase canvas */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="ember-glass-elevated overflow-hidden rounded-3xl p-3 sm:p-4 lg:col-span-8">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 px-2">
            <div className="flex items-center gap-2 text-xs font-medium text-[#334155]">
              <MapPin className="h-3.5 w-3.5 text-[#2563EB]" aria-hidden="true" />
              <span>{active.subtitle}</span>
            </div>
            <span className="font-mono text-[11px] text-[#475569]">Real Streamlit Capture</span>
          </div>
          <div className="overflow-hidden rounded-2xl border border-[#0F172A]/10 bg-white">
            <img
              src={active.image}
              alt={active.alt}
              width={1440}
              height={900}
              className="h-auto w-full object-cover object-top"
            />
          </div>
          <p className="mt-3 px-2 text-xs leading-relaxed text-[#475569]">{active.note}</p>
        </div>

        {/* Right rail: Classification legend + environmental context */}
        <aside className="ember-glass-surface flex flex-col justify-between rounded-3xl p-6 sm:p-7 lg:col-span-4">
          <div>
            <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-widest text-[#2563EB]">
              <Layers className="h-3.5 w-3.5" aria-hidden="true" />
              Frozen Risk Legend
            </div>
            <p className="mt-2.5 text-sm leading-relaxed text-[#334155]">
              Thresholds locked on 2023 validation primary cells (
              <code className="rounded bg-[#0F172A]/[0.06] px-1.5 py-0.5 font-mono text-xs text-[#0F172A]">
                configs/tiers_v1_frozen.yaml
              </code>
              ) and never recomputed on held-out test years.
            </p>

            <div className="mt-5 space-y-3">
              {FROZEN_RISK_TIERS.map((tier) => (
                <div
                  key={tier.name}
                  className="rounded-2xl border p-3.5"
                  style={{ borderColor: tier.border, backgroundColor: tier.bg }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className="inline-flex items-center gap-2 text-sm font-semibold"
                      style={{ color: tier.accent }}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: tier.dot }}
                      />
                      {tier.name}
                    </span>
                    <span className="font-mono text-[11px] font-medium text-[#1E293B]">
                      {tier.threshold}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#334155]">{tier.summary}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 border-t border-[#0F172A]/10 pt-5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#0F172A]">
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#2563EB]" aria-hidden="true" />
              Environmental Context Included
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-[#475569]">
              Every monitored cell carries centroid coordinates, 2m max/min temperature, 24h &amp;
              30-day rainfall totals, Keetch-Byram Drought Index (0–800), and recent fire lags.
            </p>
          </div>
        </aside>
      </div>
    </section>
  );
}
