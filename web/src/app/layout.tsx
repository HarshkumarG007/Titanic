import type { Metadata } from "next";
import { Cormorant_Garamond, IBM_Plex_Mono, Inter } from "next/font/google";
import "./globals.css";

const cormorant = Cormorant_Garamond({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  style: ["normal", "italic"],
  variable: "--font-cormorant",
  display: "swap",
});

const inter = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-inter",
  display: "swap",
});

const plexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-plex-mono",
  display: "swap",
});

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: "TITANIC: Beyond the Numbers — The Atlantic Archive",
  description:
    "An interactive, scientifically verified editorial investigation into the 891 labeled training and 418 unlabeled test records of the Kaggle Titanic competition dataset.",
  keywords: [
    "Titanic data analysis",
    "statistical storytelling",
    "Simpson paradox",
    "Wilson confidence interval",
    "Fisher exact test",
    "Kaggle Titanic exploratory analysis",
  ],
  authors: [{ name: "Harshkumar (HarshkumarG007)", url: "https://github.com/HarshkumarG007/Titanic" }],
  alternates: {
    canonical: "/",
  },
  openGraph: {
    title: "TITANIC: Beyond the Numbers — The Atlantic Archive",
    description:
      "Twelve chapters of statistical discovery, nonparametric curves, ticket-network homophily tests, and claim-by-claim falsification across the Titanic passenger data.",
    url: "/",
    siteName: "The Atlantic Archive",
    locale: "en_US",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "TITANIC: Beyond the Numbers — The Atlantic Archive",
    description:
      "Twelve chapters of statistical evidence, uncertainty intervals, and missing-data diagnostics on the Titanic competition dataset.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${cormorant.variable} ${inter.variable} ${plexMono.variable} scroll-smooth`}
    >
      <body className="bg-midnight text-ivory font-sans antialiased selection:bg-gold/30 selection:text-ivory">
        <a
          href="#chapter-01"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:border focus:border-gold focus:bg-midnight focus:px-4 focus:py-2 focus:font-mono focus:text-xs focus:uppercase focus:tracking-widest focus:text-champagne"
        >
          Skip to Investigation
        </a>
        {children}
      </body>
    </html>
  );
}
