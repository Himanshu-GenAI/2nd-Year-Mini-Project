import {
  Activity,
  ArrowUpRight,
  BarChart3,
  CloudSun,
  Cpu,
  FileText,
  Flame,
  MapPin,
} from "lucide-react";
import { DASHBOARD_ROUTES, EMBER_METRICS } from "@/lib/config";

export function CapabilitiesSection() {
  return (
    <section
      id="capabilities"
      tabIndex={-1}
      className="relative mx-auto max-w-7xl scroll-mt-24 px-6 py-24 sm:px-8 lg:py-32 focus:outline-none"
    >
      <div className="max-w-2xl">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[#2563EB]">
          Platform Architecture
        </p>
        <h2 className="font-heading mt-3 text-3xl font-semibold tracking-tight text-[#0F172A] sm:text-5xl">
          Six integrated layers of wildfire intelligence.
        </h2>
        <p className="mt-4 text-base leading-relaxed text-[#475569] sm:text-lg">
          Built end-to-end on real MODIS satellite records, daily meteorology, calibrated
          gradient boosting, and transparent attribution.
        </p>
      </div>

      {/* Composed asymmetric editorial Bento layout */}
      <div className="mt-14 grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* 1. Environmental Data Integration */}
        <article className="ember-glass-surface rounded-3xl p-7 sm:p-8 lg:col-span-7 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-4">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-[#0284C7]/25 bg-[#0284C7]/10 text-[#0284C7]">
                <CloudSun className="h-5 w-5" aria-hidden="true" />
              </span>
              <span className="font-mono text-xs text-[#475569]">
                NASA FIRMS · Open-Meteo Archive &amp; Forecast
              </span>
            </div>
            <h3 className="font-heading mt-6 text-2xl font-semibold tracking-tight text-[#0F172A]">
              Environmental Data Integration
            </h3>
            <p className="mt-3 max-w-xl text-sm leading-relaxed text-[#334155]">
              Synchronizes filtered 2015–2025 MODIS C6.1 active vegetation fire detections with daily
              2m max temperature, 24-hour precipitation sums, rolling heat envelopes, and recursive
              Keetch-Byram Drought Index (KBDI) state across India.
            </p>
          </div>
          <div className="mt-7 grid grid-cols-3 gap-3 border-t border-[#0F172A]/10 pt-5 font-mono text-xs">
            <div>
              <div className="text-[#475569]">Training Rows</div>
              <div className="mt-1 text-base font-semibold text-[#0F172A]">
                {EMBER_METRICS.trainRows}
              </div>
            </div>
            <div>
              <div className="text-[#475569]">Aligned Grid</div>
              <div className="mt-1 text-base font-semibold text-[#2563EB]">
                {EMBER_METRICS.monitoredCells.toLocaleString()} cells
              </div>
            </div>
            <div>
              <div className="text-[#475569]">Mesh Size</div>
              <div className="mt-1 text-base font-semibold text-[#0F172A]">
                {EMBER_METRICS.gridResolutionDeg}° × {EMBER_METRICS.gridResolutionDeg}°
              </div>
            </div>
          </div>
        </article>

        {/* 2. Machine Learning Risk Prediction */}
        <article className="ember-glass-elevated rounded-3xl p-7 sm:p-8 lg:col-span-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-4">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-[#D95D14]/25 bg-[#D95D14]/10 text-[#C2410C]">
                <Cpu className="h-5 w-5" aria-hidden="true" />
              </span>
              <span className="font-mono text-xs font-semibold text-[#C2410C]">
                {EMBER_METRICS.forecastHorizon}
              </span>
            </div>
            <h3 className="font-heading mt-6 text-2xl font-semibold tracking-tight text-[#0F172A]">
              Machine Learning Risk Prediction
            </h3>
            <p className="mt-3 text-sm leading-relaxed text-[#334155]">
              Locked XGBoost classifier ({EMBER_METRICS.modelVersion}, {EMBER_METRICS.estimators}{" "}
              trees) served through FastAPI{" "}
              <code className="rounded bg-[#0F172A]/[0.06] px-1.5 py-0.5 font-mono text-xs text-[#0F172A]">
                /predict
              </code>{" "}
              and{" "}
              <code className="rounded bg-[#0F172A]/[0.06] px-1.5 py-0.5 font-mono text-xs text-[#0F172A]">
                /predict_grid
              </code>
              , estimating calibrated new-ignition probabilities over the next 48 hours.
            </p>
          </div>
          <div className="mt-7 flex items-baseline justify-between border-t border-[#0F172A]/10 pt-5">
            <div>
              <div className="font-mono text-xs text-[#475569]">2024–2025 Locked Test PR-AUC</div>
              <div className="mt-1 text-2xl font-semibold text-[#0F172A]">
                {EMBER_METRICS.prAucModelV1.toFixed(4)}
              </div>
            </div>
            <span className="rounded-full border border-[#2563EB]/25 bg-[#2563EB]/10 px-3 py-1 font-mono text-xs font-semibold text-[#1D4ED8]">
              {EMBER_METRICS.prAucLift} baseline lift
            </span>
          </div>
        </article>

        {/* 3. Geospatial Intelligence */}
        <article className="ember-glass-surface rounded-3xl p-7 sm:p-8 lg:col-span-5 flex flex-col justify-between">
          <div>
            <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-[#2563EB]/25 bg-[#2563EB]/10 text-[#2563EB]">
              <MapPin className="h-5 w-5" aria-hidden="true" />
            </span>
            <h3 className="font-heading mt-6 text-xl font-semibold tracking-tight text-[#0F172A]">
              Geospatial Intelligence
            </h3>
            <p className="mt-3 text-sm leading-relaxed text-[#334155]">
              Interactive CartoDB Positron polygon choropleths across India&apos;s{" "}
              {EMBER_METRICS.monitoredCells.toLocaleString()} primary cells, paired with live cell
              click diagnostics, FIRMS anomaly overlays, and state filtering.
            </p>
          </div>
          <div className="mt-6 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#334155]">
            <div className="flex flex-wrap gap-2">
              <span className="rounded-lg border border-[#0F172A]/10 bg-white/80 px-2.5 py-1">
                Polygon Choroplethmap
              </span>
              <span className="rounded-lg border border-[#0F172A]/10 bg-white/80 px-2.5 py-1">
                Click-to-Inspect
              </span>
            </div>
            <a
              href={DASHBOARD_ROUTES.geospatial}
              className="inline-flex items-center gap-1 font-sans text-xs font-semibold text-[#2563EB] hover:text-[#1D4ED8] transition-colors"
            >
              Open Map
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>
        </article>

        {/* 4. Explainable AI with SHAP */}
        <article className="ember-glass-surface rounded-3xl p-7 sm:p-8 lg:col-span-7 flex flex-col justify-between">
          <div className="flex flex-col gap-6 sm:flex-row sm:items-start sm:justify-between">
            <div className="max-w-lg">
              <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-[#1D8051]/25 bg-[#36B879]/12 text-[#1D8051]">
                <Activity className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="font-heading mt-6 text-xl font-semibold tracking-tight text-[#0F172A]">
                Explainable AI with SHAP
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-[#334155]">
                Exact TreeSHAP attributions decompose each prediction into log-odds risk drivers and
                mitigating factors across {EMBER_METRICS.featureCount} features and{" "}
                {EMBER_METRICS.shapGroupCount} human-readable driver groups via FastAPI{" "}
                <code className="rounded bg-[#0F172A]/[0.06] px-1.5 py-0.5 font-mono text-xs text-[#0F172A]">
                  /explain
                </code>
                .
              </p>
            </div>
            <div className="shrink-0 rounded-2xl border border-[#0F172A]/10 bg-white/80 p-4 font-mono text-xs sm:w-56">
              <div className="flex items-center gap-1.5 text-[#475569]">
                <Flame className="h-3.5 w-3.5 text-[#C2410C]" /> Top Driver (Global)
              </div>
              <div className="mt-2 font-semibold text-[#0F172A]">fire_count_30d</div>
              <div className="mt-1 font-semibold text-[#C2410C]">0.6626 mean |SHAP|</div>
            </div>
          </div>
        </article>

        {/* 5. Risk Analytics */}
        <article className="ember-glass-surface rounded-3xl p-7 sm:p-8 lg:col-span-6 flex flex-col justify-between">
          <div>
            <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-[#2563EB]/25 bg-[#2563EB]/10 text-[#2563EB]">
              <BarChart3 className="h-5 w-5" aria-hidden="true" />
            </span>
            <h3 className="font-heading mt-5 text-xl font-semibold tracking-tight text-[#0F172A]">
              Risk Analytics
            </h3>
            <p className="mt-2.5 text-sm leading-relaxed text-[#334155]">
              Dedicated telemetry workspace analyzing multi-year FIRMS fire counts, seasonal ignition
              and Recall@10% rates, top-10 state base rates, and thermal climate envelopes.
            </p>
          </div>
          <div className="mt-5 pt-4 border-t border-[#0F172A]/10">
            <a
              href={DASHBOARD_ROUTES.riskAnalytics}
              className="inline-flex items-center gap-1 text-xs font-semibold text-[#2563EB] hover:text-[#1D4ED8] transition-colors"
            >
              Open Risk Analytics
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>
        </article>

        {/* 6. Intelligence Reporting */}
        <article className="ember-glass-surface rounded-3xl p-7 sm:p-8 lg:col-span-6 flex flex-col justify-between">
          <div>
            <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-[#8C5C00]/25 bg-[#E9B44C]/16 text-[#8C5C00]">
              <FileText className="h-5 w-5" aria-hidden="true" />
            </span>
            <h3 className="font-heading mt-5 text-xl font-semibold tracking-tight text-[#0F172A]">
              Intelligence Reporting
            </h3>
            <p className="mt-2.5 text-sm leading-relaxed text-[#334155]">
              Synthesizes verified hazard counts, priority coordinates, and dominant SHAP drivers into
              reproducible operational briefings exportable as Markdown and formatted multi-page PDFs.
            </p>
          </div>
          <div className="mt-5 pt-4 border-t border-[#0F172A]/10">
            <a
              href={DASHBOARD_ROUTES.reports}
              className="inline-flex items-center gap-1 text-xs font-semibold text-[#2563EB] hover:text-[#1D4ED8] transition-colors"
            >
              Open Intelligence Reports
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>
        </article>
      </div>
    </section>
  );
}
