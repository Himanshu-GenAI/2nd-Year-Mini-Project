import { Navbar } from "@/components/navbar";
import DimensionalWorkflowHero from "@/components/ui/dimensional-workflow-hero";
import { CapabilitiesSection } from "@/components/capabilities-section";
import { GeospatialShowcase } from "@/components/geospatial-showcase";
import { ModelIntelligenceSection } from "@/components/model-intelligence-section";
import { FinalCtaAndFooter } from "@/components/final-cta-footer";
import { emberHeroContent } from "@/data/ember-hero-content";

export default function HomePage() {
  return (
    <div id="overview" className="min-h-screen bg-[#F5F7FA] text-[#0F172A]">
      <Navbar />
      <main>
        <DimensionalWorkflowHero
          content={emberHeroContent}
          motion={{ viewportsPerChapter: 1.35, maxChapterScroll: 1350, scrub: 0.65 }}
          style={
            {
              "--color-background": "#F5F7FA",
              "--color-foreground": "#0F172A",
              "--color-card": "#FFFFFF",
              "--color-card-foreground": "#0F172A",
              "--color-muted-foreground": "#475569",
              "--color-border": "rgba(15, 23, 42, 0.11)",
              "--color-primary": "#2563EB",
              "--color-primary-foreground": "#FFFFFF",
              "--workflow-panel-background": "#FFFFFF",
              "--workflow-panel-foreground": "#0F172A",
              "--workflow-panel-muted": "#475569",
              "--workflow-canvas-background": "#F1F5FB",
              "--workflow-panel-border": "rgba(15, 23, 42, 0.12)",
              "--workflow-shadow-color": "rgba(15, 23, 42, 0.16)",
              "--workflow-signal-color": "#2563EB",
              "--workflow-code-purple": "#6D28D9",
              "--workflow-code-blue": "#2563EB",
              "--workflow-code-gold": "#B45309",
              "--font-hero-body": "var(--font-geist-sans)",
              "--font-hero-display": "var(--font-outfit)",
              "--font-hero-mono": "var(--font-geist-mono)",
            } as React.CSSProperties
          }
        />
        <CapabilitiesSection />
        <GeospatialShowcase />
        <ModelIntelligenceSection />
        <FinalCtaAndFooter />
      </main>
    </div>
  );
}
