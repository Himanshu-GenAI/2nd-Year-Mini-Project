import { Map, BarChart3, FileText, ShieldCheck, Layers } from "lucide-react";
import type { BuildChapter, ScrollExperienceContent } from "@/components/ui/dimensional-workflow-hero";
import { FROZEN_RISK_TIERS } from "@/lib/config";

function GeospatialIntelligencePanel({ chapter }: { chapter: BuildChapter }) {
  return (
    <>
      <div className="panel-top">
        <span className="panel-mark">
          <Layers />
        </span>
        <strong>{chapter.name}</strong>
        <span className="panel-status">
          <b />
          {chapter.status}
        </span>
        <span className="panel-menu">···</span>
      </div>
      <div className="build-scenes">
        <section className="build-scene frontend-scene">
          <div className="build-label">
            <span className="inline-flex items-center gap-1.5 text-[#2563EB]">
              <Map className="h-3.5 w-3.5" /> 01 · GEOGRAPHIC RISK MAPPING
            </span>
            <span>1,167 primary 0.5° India cells · Frozen P90/P97/P99.5 tiers</span>
          </div>
          <img
            src="/images/ember-overview-light.png"
            alt="EMBER 0.5-degree National Ignition Hazard Map and situational brief in light mode"
            width={1440}
            height={900}
          />
          <div className="mt-2 flex flex-wrap items-center gap-2 text-[10px]">
            {FROZEN_RISK_TIERS.map((tier) => (
              <span
                key={tier.name}
                className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono font-medium"
                style={{
                  color: tier.accent,
                  background: tier.bg,
                  border: `1px solid ${tier.border}`,
                }}
              >
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: tier.dot }}
                />
                {tier.name}
              </span>
            ))}
          </div>
        </section>

        <section className="build-scene frontend-scene">
          <div className="build-label">
            <span className="inline-flex items-center gap-1.5 text-[#0284C7]">
              <BarChart3 className="h-3.5 w-3.5" /> 02 · RISK ANALYTICS &amp; CELL INSPECTOR
            </span>
            <span>Live FastAPI /predict + /explain · MODIS FIRMS + KBDI</span>
          </div>
          <img
            src="/images/ember-geospatial-light.png"
            alt="EMBER Geospatial Intelligence workspace and live cell diagnostic inspector in light mode"
            width={1440}
            height={900}
          />
          <p className="mt-2 font-mono text-[10px] text-[#475569]">
            Illustrative dashboard capture · Click any 0.5° sector for local weather &amp; TreeSHAP attributions
          </p>
        </section>

        <section className="build-scene data-scene">
          <div className="build-label">
            <span className="inline-flex items-center gap-1.5 text-[#2563EB]">
              <FileText className="h-3.5 w-3.5" /> 03 · INTELLIGENCE REPORTS
            </span>
            <span>Deterministic situational template · Markdown &amp; PDF export</span>
          </div>
          <h3>Operational briefings built from verified scores.</h3>
          <div className="db-toolbar">
            <b>src/reports/llm_report.py</b>
            <span>Markdown + Multi-Page PDF</span>
          </div>
          <table>
            <thead>
              <tr>
                <th>Section</th>
                <th>Grounded Input Source</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Executive Summary</td>
                <td><b>Monitored cells · &gt;= P97 alerts · Mean 48h probability</b></td>
              </tr>
              <tr>
                <td>Priority Hotspots</td>
                <td><b>Top scored 0.5° grid sectors with lat/lon coordinates</b></td>
              </tr>
              <tr>
                <td>Key Risk Drivers</td>
                <td><b>Dominant global &amp; local TreeSHAP log-odds impacts</b></td>
              </tr>
            </tbody>
          </table>
          <p className="build-note">
            Every briefing pairs reproducible prediction summaries with traceable SHAP evidence.
          </p>
        </section>
      </div>
      <div className="panel-bottom">
        <span>
          <ShieldCheck />
          {chapter.footer}
        </span>
      </div>
    </>
  );
}

const chapterThreeBase: BuildChapter = {
  kind: "build",
  name: "Geospatial Intelligence",
  tag: "ACTIONABLE VISUAL INTELLIGENCE",
  title: ["From spatial risk maps", "to localized briefings."],
  description:
    "Translate 48-hour probabilities into an interactive 0.5° map canvas, seasonal risk analytics, localized cell diagnostics, and operational reports.",
  color: "#0284C7",
  steps: [
    {
      title: "Geographic risk mapping",
      body: "Visualize calibrated ignition tiers across 1,167 primary 0.5° India grid cells and daily MODIS FIRMS detections.",
    },
    {
      title: "Risk analytics & localized diagnostics",
      body: "Inspect seasonal base fire rates, temperature envelopes, and per-cell weather + live FastAPI TreeSHAP attributions.",
    },
    {
      title: "Intelligence reports",
      body: "Compile verified forecast telemetry and top SHAP risk drivers into downloadable Markdown and PDF situational briefings.",
    },
  ],
  status: "Streamlit 5-page intelligence suite",
  footer: "Geographic mapping · Risk analytics · Cell inspector · Intelligence reports",
};

export const emberHeroContent: ScrollExperienceContent = {
  ariaLabel: "EMBER Wildfire Risk Intelligence storytelling experience",
  skip: { label: "Skip animated narrative to capabilities", target: "#capabilities" },
  intro: {
    eyebrow: "WILDFIRE RISK INTELLIGENCE",
    title: {
      lines: ["See the risk.", "Before the fire."],
      emphasis: "Before the fire.",
    },
    description: [
      "Turning environmental data, geospatial intelligence and machine learning into a clearer picture of wildfire risk.",
    ],
    cta: "Explore EMBER",
    secondaryCta: { label: "Discover the technology", href: "#methodology" },
    backdropImage: {
      src: "/images/hero-terrain-light.jpg",
      alt: "Minimalist daylight topographic mountain contour visualization with three amber thermal markers",
    },
  },
  chapters: [
    {
      kind: "workflow",
      name: "Environmental Intelligence",
      tag: "CHAPTER 01 · DATA FUSION",
      title: ["Environmental signals.", "Aligned on a 0.5° grid."],
      description:
        "EMBER unifies satellite active-fire history with daily meteorological telemetry across 1,167 validated cells in India.",
      color: "#2563EB",
      status: "NASA FIRMS + Open-Meteo",
      panelLabel: "Conceptual pipeline",
      footerLabel: "ILLUSTRATIVE DATA FLOW · 2015–2025 ARCHIVE",
      steps: [
        {
          title: "NASA FIRMS fire detections",
          body: "Ingests filtered MODIS C6.1 vegetation fire detections to track 7d, 30d, and spatial neighbor activity.",
        },
        {
          title: "Open-Meteo weather information",
          body: "Collects daily 2m maximum temperature, 24h precipitation sums, rolling heat windows, and dry-day counts.",
        },
        {
          title: "Geographic grid & environmental features",
          body: "Computes recursive Keetch-Byram Drought Index (KBDI) and seasonal cycles across 1,167 cells at 0.5° resolution.",
        },
      ],
      diagram: {
        nodes: [
          {
            icon: "flame",
            label: "NASA FIRMS",
            caption: "MODIS C6.1 DETECTIONS",
            x: 5,
            y: 19,
            step: 0,
            color: "#D95D14",
          },
          {
            icon: "cloud-sun",
            label: "Open-Meteo",
            caption: "TMAX & PRECIPITATION",
            x: 5,
            y: 59,
            step: 1,
            color: "#0284C7",
          },
          {
            icon: "map-pin",
            label: "0.5° India Mesh",
            caption: "1,167 VALIDATED CELLS",
            x: 37,
            y: 39,
            step: 2,
            color: "#2563EB",
          },
          {
            icon: "layers",
            label: "21 Features + KBDI",
            caption: "SPATIOTEMPORAL MATRIX",
            x: 71,
            y: 39,
            step: 2,
            color: "#1D8051",
          },
        ],
        edges: [
          { from: 0, to: 2 },
          { from: 1, to: 2 },
          { from: 2, to: 3 },
        ],
        gradient: ["#0284C7", "#2563EB", "#1D8051"],
        note: "ILLUSTRATIVE ARCHITECTURE · NOT A LIVE EXECUTION TRACE",
      },
    },
    {
      kind: "workflow",
      name: "Risk Prediction",
      tag: "CHAPTER 02 · ML & SHAP",
      title: ["Calibrated 48-hour", "ignition estimation."],
      description:
        "A locked XGBoost classifier scores next-48h new-ignition probability, maps frozen risk tiers, and attributes every factor with TreeSHAP.",
      color: "#D95D14",
      status: "XGBoost v1 + TreeSHAP",
      panelLabel: "Conceptual pipeline",
      footerLabel: "LOCKED 2024–2025 PROTOCOL · PR-AUC 0.3007",
      steps: [
        {
          title: "Environmental feature processing",
          body: "Transforms recent fire counts, 7-day neighbor pressure, drought deficit, rainfall sums, and thermal trends into 21 features.",
        },
        {
          title: "Active wildfire prediction model",
          body: "Runs the 455-tree Model v1 XGBoost classifier via FastAPI /predict to estimate 48-hour ignition probability.",
        },
        {
          title: "Risk classification & SHAP explanation",
          body: "Maps scores to frozen P90/P97/P99.5 tiers (Low to Extreme) and returns local TreeSHAP log-odds explanations via /explain.",
        },
      ],
      diagram: {
        nodes: [
          {
            icon: "database",
            label: "Feature Processor",
            caption: "21 ALIGNED INPUTS",
            x: 4,
            y: 39,
            step: 0,
            color: "#2563EB",
          },
          {
            icon: "cpu",
            label: "Model v1 XGBoost",
            caption: "455 TREES · 48H SCORE",
            x: 37,
            y: 39,
            step: 1,
            color: "#D95D14",
          },
          {
            icon: "shield-check",
            label: "Risk Tiers",
            caption: "LOW · MOD · HIGH · EXT",
            x: 71,
            y: 18,
            step: 2,
            color: "#C53030",
          },
          {
            icon: "activity",
            label: "TreeSHAP /explain",
            caption: "PER-CELL DRIVERS",
            x: 71,
            y: 59,
            step: 2,
            color: "#0284C7",
          },
        ],
        edges: [
          { from: 0, to: 1 },
          { from: 1, to: 2 },
          { from: 1, to: 3 },
        ],
        gradient: ["#2563EB", "#D95D14", "#0284C7"],
        note: "EXPLANATORY MODEL PIPELINE · FROZEN VALIDATION THRESHOLDS",
      },
    },
    {
      ...chapterThreeBase,
      panel: <GeospatialIntelligencePanel chapter={chapterThreeBase} />,
    },
  ],
  finale: {
    eyebrow: "CALIBRATED MONITORING ACROSS INDIA",
    title: {
      lines: ["Clarity across climate,", "terrain and time."],
      emphasis: "terrain and time.",
    },
    cta: { label: "Inspect platform capabilities", href: "#capabilities" },
  },
  navLabel: "Explore EMBER workflow chapters",
  footer: {
    disclaimer: "EXPLANATORY VISUALIZATION · REAL METRICS DOCUMENTED BELOW",
    scrollHint: "SCROLL TO EXPLORE",
  },
};
