import { ImageResponse } from "next/og";

export const dynamic = "force-static";
export const alt = "TITANIC: Beyond the Numbers — The Atlantic Archive (1912 Data Investigation)";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          background: "linear-gradient(135deg, #091522 0%, #10283B 100%)",
          color: "#F4EFE5",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: "64px 72px",
          border: "8px solid rgba(197, 164, 109, 0.45)",
          fontFamily: "Georgia, serif",
        }}
      >
        <div
          style={{
            fontSize: 22,
            letterSpacing: "0.24em",
            color: "#C5A46D",
            textTransform: "uppercase",
          }}
        >
          THE ATLANTIC ARCHIVE · 1912 DATA INVESTIGATION
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <div style={{ display: "flex", flexDirection: "column", fontSize: 78, lineHeight: 1.04, fontWeight: 600 }}>
            <span>The Sea Remembers.</span>
            <span style={{ color: "#E4D3B2", fontStyle: "italic" }}>
              The Data Reveals.
            </span>
          </div>
          <div style={{ fontSize: 28, color: "#D4CFC4", maxWidth: 940, lineHeight: 1.35 }}>
            Twelve chapters of statistical reproduction, Wilson intervals, ticket-group network
            permutation checks, and strict label-scope accounting.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            borderTop: "2px solid rgba(197, 164, 109, 0.35)",
            paddingTop: 22,
            fontSize: 21,
            color: "#8493A0",
          }}
        >
          <span>891 Labeled Train Rows · 38.38% Observed Survival</span>
          <span>418 Unlabeled Test Rows Excluded from Outcome Rates</span>
        </div>
      </div>
    ),
    size,
  );
}
