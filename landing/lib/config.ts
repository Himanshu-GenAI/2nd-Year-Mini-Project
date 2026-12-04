const BASE_DASHBOARD_URL = (
  process.env.NEXT_PUBLIC_DASHBOARD_URL?.trim() || "http://localhost:8501"
).replace(/\/+$/, "");

export const DASHBOARD_URL = BASE_DASHBOARD_URL;

export const DASHBOARD_ROUTES = {
  overview: `${BASE_DASHBOARD_URL}/overview`,
  geospatial: `${BASE_DASHBOARD_URL}/geospatial`,
  riskAnalytics: `${BASE_DASHBOARD_URL}/risk-analytics`,
  modelIntelligence: `${BASE_DASHBOARD_URL}/model-intelligence`,
  reports: `${BASE_DASHBOARD_URL}/reports`,
} as const;

export const REPOSITORY_URL =
  "https://github.com/Himanshu-GenAI/2nd-Year-Mini-Project";

/**
 * Verified figures from configs/model_v1_frozen.yaml, configs/tiers_v1_frozen.yaml,
 * docs/audit/grid_summary.csv, docs/audit/test_results.csv, and docs/audit/shap_global_v1_groups.csv.
 */
export const EMBER_METRICS = {
  monitoredCells: 1167,
  candidateCells: 3968,
  gridResolutionDeg: 0.5,
  modelVersion: "v1_tuned_20261121",
  estimators: 455,
  featureCount: 21,
  shapGroupCount: 8,
  forecastHorizon: "48h (t+1..t+2)",
  trainRows: "3,049,751",
  trainPeriod: "2015–2022",
  valRows: "373,605",
  valPeriod: "2023",
  testRows: "742,382",
  testDates: 728,
  testPeriod: "2024–2025",
  prAucModelV1: 0.3007,
  prAucClimatology: 0.2386,
  prAucLift: "5.95×",
  baseRate: "5.05%",
  recallTop10V1: "43.8%",
  recallTop10Climatology: "38.5%",
  precisionTop5V1: "26.2%",
  brierV1: 0.0406,
  brierClimatology: 0.0425,
} as const;

export const FROZEN_RISK_TIERS = [
  {
    name: "Low",
    threshold: "< 0.134 (< P90)",
    share2023: "90.0%",
    accent: "#1D8051",
    dot: "#36B879",
    bg: "rgba(54, 184, 121, 0.12)",
    border: "rgba(54, 184, 121, 0.36)",
    summary: "Baseline ignition conditions across routine seasonal background.",
  },
  {
    name: "Moderate",
    threshold: "0.134 – 0.274 (P90–P97)",
    share2023: "7.0%",
    accent: "#8C5C00",
    dot: "#E9B44C",
    bg: "rgba(233, 180, 76, 0.14)",
    border: "rgba(233, 180, 76, 0.42)",
    summary: "Elevated thermal or drying deficit requiring regional watch.",
  },
  {
    name: "High",
    threshold: "0.274 – 0.470 (P97–P99.5)",
    share2023: "2.5%",
    accent: "#A84506",
    dot: "#F28B45",
    bg: "rgba(242, 139, 69, 0.14)",
    border: "rgba(242, 139, 69, 0.42)",
    summary: "Active neighbor fire pressure paired with sustained heat or low rain.",
  },
  {
    name: "Extreme",
    threshold: ">= 0.470 (>= P99.5)",
    share2023: "0.5%",
    accent: "#C53030",
    dot: "#E45454",
    bg: "rgba(228, 84, 84, 0.12)",
    border: "rgba(228, 84, 84, 0.40)",
    summary: "Critical 48-hour ignition likelihood (55.9% pooled test precision).",
  },
] as const;

export const SHAP_DRIVER_GROUPS = [
  { group: "Fires in this cell, last 30 days", feature: "fire_count_30d", meanAbsShap: 0.6626 },
  { group: "Fires in nearby cells, last 7 days", feature: "neighbour_fire_7d", meanAbsShap: 0.4621 },
  { group: "Regional baseline", feature: "lat_c · lon_c", meanAbsShap: 0.4463 },
  { group: "Recent rainfall", feature: "precip_t0 · precip_sum_30d · days_since_rain", meanAbsShap: 0.3353 },
  { group: "Seasonal baseline", feature: "month_cos · month_sin", meanAbsShap: 0.3303 },
  { group: "Recent heat", feature: "tmax_t0 · tmax_mean_7d", meanAbsShap: 0.1834 },
  { group: "Drought index (KBDI)", feature: "kbdi · kbdi_change_7d", meanAbsShap: 0.1648 },
  { group: "Fires in this cell, last 7 days", feature: "fire_count_7d", meanAbsShap: 0.0789 },
] as const;
