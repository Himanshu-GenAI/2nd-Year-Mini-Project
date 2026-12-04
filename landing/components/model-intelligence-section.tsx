import { ArrowUpRight } from "lucide-react";
import { DASHBOARD_ROUTES, EMBER_METRICS, SHAP_DRIVER_GROUPS } from "@/lib/config";

const BENCHMARK_ROWS = [
  {
    label: "PR-AUC (Pooled 2024–2025)",
    v1: "0.3007",
    clim: "0.2386",
    note: "5.95× over 5.05% base rate",
  },
  {
    label: "Recall@Top 10% Daily",
    v1: "43.8%",
    clim: "38.5%",
    note: "+5.3 pp operational capture",
  },
  {
    label: "Precision@Top 5% Daily",
    v1: "26.2%",
    clim: "22.1%",
    note: "Top-ventile alert purity",
  },
  {
    label: "Brier Calibration Score",
    v1: "0.0406",
    clim: "0.0425",
    note: "Lower error without distortion",
  },
] as const;

export function ModelIntelligenceSection() {
  const maxShap = SHAP_DRIVER_GROUPS[0].meanAbsShap;

  return (
    <section
      id="methodology"
      className="relative mx-auto max-w-7xl scroll-mt-24 px-6 py-24 sm:px-8 lg:py-32 border-t border-[#0F172A]/10"
    >
      <div className="grid grid-cols-1 gap-12 lg:grid-cols-12 lg:items-start">
        <div className="lg:col-span-5">
          <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[#2563EB]">
            Model Intelligence
          </p>
          <h2 className="font-heading mt-3 text-3xl font-semibold tracking-tight text-[#0F172A] sm:text-5xl">
            Calibrated predictions, transparent attribution.
          </h2>
          <p className="mt-4 text-base leading-relaxed text-[#475569]">
            Model v1 (
            <code className="rounded bg-[#0F172A]/[0.06] px-1.5 py-0.5 font-mono text-sm text-[#0F172A]">
              {EMBER_METRICS.modelVersion}
            </code>
            ) is trained chronologically on {EMBER_METRICS.trainRows} cell-days (
            {EMBER_METRICS.trainPeriod}), calibrated and threshold-locked on{" "}
            {EMBER_METRICS.valRows} rows ({EMBER_METRICS.valPeriod}), and evaluated once on{" "}
            {EMBER_METRICS.testRows} locked test rows ({EMBER_METRICS.testDates} dates across{" "}
            {EMBER_METRICS.testPeriod}).
          </p>
          <div className="mt-5">
            <a
              href={DASHBOARD_ROUTES.modelIntelligence}
              className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#2563EB] hover:text-[#1D4ED8] transition-colors"
            >
              Inspect live Model Intelligence
              <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </a>
          </div>

          {/* Verified benchmark table */}
          <div className="ember-glass-surface mt-8 rounded-3xl p-6">
            <div className="flex items-center justify-between border-b border-[#0F172A]/10 pb-3">
              <span className="text-sm font-semibold text-[#0F172A]">
                Locked 2024–2025 Test Protocol
              </span>
              <span className="font-mono text-[11px] font-medium text-[#2563EB]">
                new_fire_next_48h
              </span>
            </div>
            <div className="mt-4 divide-y divide-[#0F172A]/10">
              {BENCHMARK_ROWS.map((row) => (
                <div key={row.label} className="py-3 first:pt-0 last:pb-0">
                  <div className="flex items-baseline justify-between gap-4">
                    <span className="text-xs font-medium text-[#1E293B]">{row.label}</span>
                    <div className="flex items-baseline gap-3 font-mono text-xs">
                      <span className="text-[#475569]">Clim: {row.clim}</span>
                      <span className="text-sm font-semibold text-[#2563EB]">v1: {row.v1}</span>
                    </div>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#475569]">{row.note}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Model Intelligence light screenshot card */}
          <div className="ember-glass-surface mt-5 overflow-hidden rounded-3xl p-3">
            <img
              src="/images/ember-model-light.png"
              alt="EMBER Light Liquid Glass Model Intelligence evaluation leaderboard and tier hit-rate view"
              width={1440}
              height={900}
              className="h-auto w-full rounded-2xl border border-[#0F172A]/10 object-cover object-top"
            />
            <p className="mt-2.5 px-2 text-[11px] text-[#475569]">
              Dedicated Model Intelligence tab inside EMBER comparing Model v1 against climatology
              baselines with bootstrap confidence intervals and calibration plots.
            </p>
          </div>
        </div>

        {/* Right column: TreeSHAP driver groups + calibration curve */}
        <div className="space-y-6 lg:col-span-7">
          <div className="ember-glass-elevated rounded-3xl p-7 sm:p-8">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="font-heading text-xl font-semibold text-[#0F172A]">
                  Global TreeSHAP Driver Attribution
                </h3>
                <p className="mt-1 text-sm text-[#475569]">
                  Mean |SHAP| magnitude in log-odds units across 20,000 primary 2023 validation
                  samples (
                  <code className="font-mono text-xs text-[#1E293B]">
                    docs/audit/shap_global_v1_groups.csv
                  </code>
                  ).
                </p>
              </div>
              <span className="rounded-full border border-[#2563EB]/25 bg-[#2563EB]/10 px-3 py-1 font-mono text-xs font-medium text-[#1D4ED8]">
                {EMBER_METRICS.featureCount} features · {EMBER_METRICS.shapGroupCount} groups
              </span>
            </div>

            <div className="mt-7 space-y-4">
              {SHAP_DRIVER_GROUPS.map((item, idx) => {
                const widthPct = Math.max(8, Math.round((item.meanAbsShap / maxShap) * 100));
                const isFire = item.group.toLowerCase().includes("fire");
                const isWeather =
                  item.group.toLowerCase().includes("rain") ||
                  item.group.toLowerCase().includes("heat") ||
                  item.group.toLowerCase().includes("drought");
                const barColor = isFire ? "#EA580C" : isWeather ? "#0284C7" : "#2563EB";

                return (
                  <div key={item.group}>
                    <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
                      <div className="flex items-center gap-2.5">
                        <span className="font-mono text-xs text-[#64748B]">0{idx + 1}</span>
                        <span className="font-medium text-[#0F172A]">{item.group}</span>
                        <span className="hidden font-mono text-[11px] text-[#64748B] sm:inline">
                          ({item.feature})
                        </span>
                      </div>
                      <span className="font-mono text-xs font-semibold text-[#0F172A]">
                        {item.meanAbsShap.toFixed(4)}
                      </span>
                    </div>
                    <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[#0F172A]/[0.08]">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${widthPct}%`,
                          background: `linear-gradient(90deg, ${barColor}CC, ${barColor})`,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="ember-glass-surface grid grid-cols-1 gap-6 rounded-3xl p-6 sm:grid-cols-12 sm:items-center">
            <div className="sm:col-span-6">
              <h4 className="font-heading text-lg font-semibold text-[#0F172A]">
                Unadjusted Log-Loss Calibration
              </h4>
              <p className="mt-2 text-sm leading-relaxed text-[#334155]">
                4-quarter blocked cross-validation evaluated post-hoc isotonic scaling and retained
                raw XGBoost probabilities because uncalibrated outputs achieved superior Brier accuracy
                (<code className="font-mono text-xs font-semibold text-[#0F172A]">0.0406</code> on
                2024–2025 test).
              </p>
            </div>
            <div className="overflow-hidden rounded-2xl border border-[#0F172A]/10 bg-white p-2 sm:col-span-6">
              <img
                src="/images/ember-reliability.png"
                alt="EMBER Model v1 reliability calibration diagram on 2023 validation primary set"
                width={800}
                height={520}
                className="h-auto w-full rounded-lg object-contain"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
