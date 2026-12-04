import type { Metadata } from "next";
import { Geist, Geist_Mono, Outfit } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

const outfit = Outfit({
  variable: "--font-outfit",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "EMBER — Wildfire Risk Intelligence",
  description:
    "Turning NASA FIRMS satellite detections, Open-Meteo environmental telemetry, calibrated XGBoost inference, and TreeSHAP explainability into 48-hour wildfire risk intelligence across India.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} ${outfit.variable} h-full antialiased`}
    >
      <body className="min-h-full bg-[#F5F7FA] text-[#0F172A] flex flex-col selection:bg-[#3478F6]/20 selection:text-[#0F172A]">
        {children}
      </body>
    </html>
  );
}
