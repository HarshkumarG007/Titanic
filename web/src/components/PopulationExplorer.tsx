"use client";

import React, { useState } from "react";
import type { AgeBinItem, AtlanticArchivePayload, GroupSummaryItem } from "@/lib/types";

type DimensionKey = "pclass" | "age" | "sex" | "embarked" | "family";

interface PopulationRow {
  key: string;
  label: string;
  n: number;
  sharePct: number;
  survived: number;
  perished: number;
  survivalRate: number;
  wilsonLow: number;
  wilsonHigh: number;
  isMissingStratum: boolean;
}

interface PopulationExplorerProps {
  population: AtlanticArchivePayload["chapter01_population"];
  totalN: number;
}

const DIMENSION_TABS: { key: DimensionKey; label: string; summaryNote: string }[] = [
  {
    key: "pclass",
    label: "Ticket Class",
    summaryNote: "More than half of the 891 labeled training observations (55.1%) traveled in 3rd Class.",
  },
  {
    key: "age",
    label: "Age (incl. Missing)",
    summaryNote:
      "Age is recorded for 714 observations (median 28.0 yr) and missing for 177 (19.9%)—136 of them in 3rd Class.",
  },
  {
    key: "sex",
    label: "Recorded Sex",
    summaryNote: "Male records outnumber female records nearly 2:1 (64.8% vs. 35.2%) in the labeled sample.",
  },
  {
    key: "embarked",
    label: "Embarkation Port",
    summaryNote: "Southampton accounts for 72.3% of training rows; 2 Class-1 observations omit embarkation port.",
  },
  {
    key: "family",
    label: "Family Structure",
    summaryNote:
      "Family size combines recorded siblings/spouses + parents/children + 1. 60.3% appear as solo manifest entries.",
  },
];

function mapGroupItems(items: GroupSummaryItem[]): PopulationRow[] {
  return items.map((it) => ({
    key: it.key,
    label: it.label,
    n: it.n,
    sharePct: it.share_pct,
    survived: it.survived,
    perished: it.perished,
    survivalRate: it.survival_rate,
    wilsonLow: it.wilson_low,
    wilsonHigh: it.wilson_high,
    isMissingStratum: it.key === "Missing",
  }));
}

function mapAgeItems(items: AgeBinItem[], totalN: number): PopulationRow[] {
  return items.map((it) => ({
    key: it.bin,
    label: it.bin,
    n: it.n,
    sharePct: Number(((it.n / totalN) * 100).toFixed(2)),
    survived: it.survived,
    perished: it.perished,
    survivalRate: it.survival_rate,
    wilsonLow: it.wilson_low,
    wilsonHigh: it.wilson_high,
    isMissingStratum: it.is_missing_bin,
  }));
}

export function PopulationExplorer({ population, totalN }: PopulationExplorerProps) {
  const [activeDim, setActiveDim] = useState<DimensionKey>("pclass");
  const [showOutcomes, setShowOutcomes] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);

  let rows: PopulationRow[];
  if (activeDim === "pclass") {
    rows = mapGroupItems(population.pclass);
  } else if (activeDim === "sex") {
    rows = mapGroupItems(population.sex);
  } else if (activeDim === "embarked") {
    rows = mapGroupItems(population.embarked);
  } else if (activeDim === "family") {
    rows = mapGroupItems(population.family_group);
  } else {
    rows = mapAgeItems(population.age_bins, totalN);
  }

  const maxN = Math.max(...rows.map((r) => r.n), 1);
  const tabMeta = DIMENSION_TABS.find((t) => t.key === activeDim) ?? DIMENSION_TABS[0];
  const focusedRow = rows.find((r) => r.key === selectedKey) ?? rows[0];

  const chartWidth = 580;
  const labelWidth = 130;
  const statsColWidth = 165;
  const barTrackWidth = chartWidth - labelWidth - statsColWidth;
  const rowHeight = 38;
  const topPad = 24;
  const svgHeight = topPad + rows.length * rowHeight + 16;

  return (
    <div className="border border-atlantic/20 bg-paper/55 p-5 sm:p-7">
      <div className="flex flex-col justify-between gap-4 border-b border-atlantic/15 pb-4 sm:flex-row sm:items-center">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
            Interactive Distribution Explorer · Train Sample (n = {totalN})
          </p>
          <p className="mt-1 text-sm text-midnight/85">{tabMeta.summaryNote}</p>
        </div>

        <button
          type="button"
          aria-pressed={showOutcomes}
          onClick={() => setShowOutcomes((v) => !v)}
          className={`shrink-0 border px-3.5 py-2 font-mono text-[11px] uppercase tracking-[0.14em] transition-colors ${
            showOutcomes
              ? "border-survived bg-survived/15 text-midnight"
              : "border-atlantic/30 bg-ivory text-atlantic hover:border-gold"
          }`}
        >
          {showOutcomes ? "✓ Outcome Proportions Shown" : "+ Overlay Recorded Outcomes"}
        </button>
      </div>

      {/* Dimension tabs */}
      <div
        role="tablist"
        aria-label="Passenger population dimensions"
        className="mt-4 flex flex-wrap gap-2"
      >
        {DIMENSION_TABS.map((tab, tabIdx) => {
          const isActive = tab.key === activeDim;
          return (
            <button
              key={tab.key}
              id={`population-tab-${tab.key}`}
              role="tab"
              aria-selected={isActive}
              aria-controls="population-explorer-panel"
              type="button"
              onClick={() => {
                setActiveDim(tab.key);
                setSelectedKey(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                  e.preventDefault();
                  const delta = e.key === "ArrowRight" ? 1 : -1;
                  const nextTab = DIMENSION_TABS[(tabIdx + delta + DIMENSION_TABS.length) % DIMENSION_TABS.length];
                  setActiveDim(nextTab.key);
                  setSelectedKey(null);
                  document.getElementById(`population-tab-${nextTab.key}`)?.focus();
                }
              }}
              className={`border px-3 py-1.5 font-mono text-xs transition-colors ${
                isActive
                  ? "border-midnight bg-midnight text-ivory"
                  : "border-atlantic/20 bg-ivory/80 text-atlantic hover:border-gold"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Accessible custom SVG proportional bar explorer */}
      <div
        id="population-explorer-panel"
        role="tabpanel"
        aria-labelledby={`population-tab-${activeDim}`}
        className="mt-5 w-full min-w-0"
      >
        <svg
          viewBox={`0 0 ${chartWidth} ${svgHeight}`}
          className="h-auto w-full max-w-full"
          role="img"
          aria-label={`Population bar chart for ${tabMeta.label} across ${totalN} training records`}
        >
          <defs>
            <pattern
              id="missingHatch"
              width="6"
              height="6"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <line x1="0" y1="0" x2="0" y2="6" stroke="#82909B" strokeWidth="2.2" />
            </pattern>
          </defs>

          <text
            x={labelWidth}
            y={12}
            className="fill-atlantic/70 font-mono text-[10px]"
          >
            Passenger Count (Denominator: n = {totalN})
          </text>

          {rows.map((row, idx) => {
            const y = topPad + idx * rowHeight;
            const totalW = (row.n / maxN) * barTrackWidth;
            const survW = showOutcomes ? (row.survived / maxN) * barTrackWidth : 0;
            const diedW = showOutcomes ? (row.perished / maxN) * barTrackWidth : 0;
            const isSelected = focusedRow.key === row.key;

            return (
              <g
                key={row.key}
                tabIndex={0}
                role="button"
                aria-label={`${row.label}: ${row.n} passengers (${row.sharePct}% of sample), ${(row.survivalRate * 100).toFixed(1)}% survived`}
                onClick={() => setSelectedKey(row.key)}
                onFocus={() => setSelectedKey(row.key)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setSelectedKey(row.key);
                  }
                }}
                className="cursor-pointer outline-none"
              >
                <rect
                  x={0}
                  y={y}
                  width={chartWidth}
                  height={rowHeight - 4}
                  fill={isSelected ? "rgba(197, 164, 109, 0.16)" : "transparent"}
                />
                <text
                  x={labelWidth - 10}
                  y={y + 21}
                  textAnchor="end"
                  className={`font-sans text-[12px] ${
                    row.isMissingStratum ? "fill-atlantic/80 italic" : "fill-midnight font-medium"
                  }`}
                >
                  {row.label}
                </text>

                {/* Track */}
                <rect
                  x={labelWidth}
                  y={y + 8}
                  width={barTrackWidth}
                  height={18}
                  fill="#EAE1D2"
                  stroke="rgba(16,40,59,0.08)"
                />

                {!showOutcomes ? (
                  <rect
                    x={labelWidth}
                    y={y + 8}
                    width={Math.max(totalW, 2)}
                    height={18}
                    fill={row.isMissingStratum ? "url(#missingHatch)" : "#183D55"}
                    stroke={row.isMissingStratum ? "#82909B" : "none"}
                  />
                ) : (
                  <>
                    <rect
                      x={labelWidth}
                      y={y + 8}
                      width={survW}
                      height={18}
                      fill="#4C9A83"
                    />
                    <rect
                      x={labelWidth + survW}
                      y={y + 8}
                      width={diedW}
                      height={18}
                      fill="#B76B66"
                    />
                  </>
                )}

                <text
                  x={labelWidth + barTrackWidth + 10}
                  y={y + 21}
                  className="fill-midnight font-mono text-[11px]"
                >
                  {showOutcomes
                    ? `n=${row.n} · ${(row.survivalRate * 100).toFixed(1)}% surv`
                    : `n=${row.n} (${row.sharePct.toFixed(1)}%)`}
                </text>
              </g>
            );
          })}
        </svg>

      {/* Selected bar factual readout strip */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-atlantic/15 pt-3.5 text-xs">
        <div className="flex flex-wrap items-center gap-4 font-mono text-midnight">
          <span>
            Selected: <strong>{focusedRow.label}</strong>
          </span>
          <span>
            Count: <strong>{focusedRow.n}</strong> ({focusedRow.sharePct.toFixed(1)}% of{" "}
            {totalN})
          </span>
          {showOutcomes && (
            <>
              <span className="text-[#1F6A57]">
                Survived: <strong>{focusedRow.survived}</strong>
              </span>
              <span className="text-perishedInk">
                Perished: <strong>{focusedRow.perished}</strong>
              </span>
              <span>
                95% Wilson CI:{" "}
                <strong>
                  {(focusedRow.wilsonLow * 100).toFixed(1)}%–
                  {(focusedRow.wilsonHigh * 100).toFixed(1)}%
                </strong>
              </span>
            </>
          )}
        </div>
        {focusedRow.n < 15 && (
          <span className="border border-perishedInk/50 bg-perished/10 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-perishedInk">
            Small Sample Caution (n &lt; 15)
          </span>
        )}
      </div>
      </div>
    </div>
  );
}
