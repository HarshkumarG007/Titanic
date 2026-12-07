"use client";

import React, { useMemo, useState } from "react";
import { compareCohorts, filterRecords, formatPValue } from "@/lib/statistics";
import type {
  AtlanticArchivePayload,
  ComparisonPreset,
  EvidenceItem,
  GroupFilterSpec,
} from "@/lib/types";
import { ScrollReveal } from "./ScrollReveal";

interface Chapter03ComparisonLabProps {
  data: AtlanticArchivePayload;
  onInspectCustomEvidence: (item: EvidenceItem) => void;
}

const DEFAULT_A: GroupFilterSpec = { sex: "female" };
const DEFAULT_B: GroupFilterSpec = { sex: "male" };

function describeFilter(labelPrefix: string, f: GroupFilterSpec): string {
  const parts: string[] = [];
  if (f.pclass && f.pclass !== "all") parts.push(`Class ${f.pclass}`);
  if (f.sex && f.sex !== "all") parts.push(f.sex === "female" ? "Female" : "Male");
  if (f.ageBand && f.ageBand !== "all") parts.push(f.ageBand);
  if (f.embarked && f.embarked !== "all") {
    const embMap: Record<string, string> = {
      S: "Southampton (S)",
      C: "Cherbourg (C)",
      Q: "Queenstown (Q)",
      Missing: "Missing Port",
    };
    parts.push(embMap[f.embarked] ?? f.embarked);
  }
  if (f.family && f.family !== "all") parts.push(f.family);
  if (f.cabinStatus && f.cabinStatus !== "all") parts.push(`${f.cabinStatus} Cabin`);
  return parts.length > 0 ? parts.join(" · ") : `${labelPrefix} (All Train Rows)`;
}

interface CohortControlCardProps {
  title: string;
  accentClass: string;
  markerSymbol: string;
  filters: GroupFilterSpec;
  n: number;
  survived: number;
  ageMissingCount: number;
  onChange: (next: GroupFilterSpec) => void;
}

function CohortControlCard({
  title,
  accentClass,
  markerSymbol,
  filters,
  n,
  survived,
  ageMissingCount,
  onChange,
}: CohortControlCardProps) {
  const updateField = <K extends keyof GroupFilterSpec>(key: K, value: GroupFilterSpec[K]) => {
    onChange({ ...filters, [key]: value });
  };

  return (
    <div className="border border-atlantic/20 bg-ivory p-5">
      <div className="flex items-start justify-between gap-3 border-b border-atlantic/15 pb-3">
        <div>
          <p className={`font-mono text-xs uppercase tracking-[0.18em] ${accentClass}`}>
            {markerSymbol} {title}
          </p>
          <p className="mt-1 text-sm font-medium text-midnight">
            {describeFilter(title, filters)}
          </p>
        </div>
        <div className="text-right font-mono">
          <p className="text-sm font-semibold text-midnight">n = {n}</p>
          <p className="text-[11px] text-atlantic/75">
            {n > 0 ? `${survived} survived (${((survived / n) * 100).toFixed(1)}%)` : "Empty slice"}
          </p>
        </div>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
        <label className="flex flex-col gap-1 text-[11px]">
          <span className="font-mono uppercase tracking-wider text-atlantic/75">Class</span>
          <select
            aria-label={`${title} passenger class`}
            value={filters.pclass ?? "all"}
            onChange={(e) => updateField("pclass", e.target.value as GroupFilterSpec["pclass"])}
            className="border border-atlantic/25 bg-paper/60 px-2.5 py-1.5 text-xs text-midnight"
          >
            <option value="all">All Classes</option>
            <option value="1">1st Class</option>
            <option value="2">2nd Class</option>
            <option value="3">3rd Class</option>
          </select>
        </label>

        <label className="flex flex-col gap-1 text-[11px]">
          <span className="font-mono uppercase tracking-wider text-atlantic/75">Sex</span>
          <select
            aria-label={`${title} recorded sex`}
            value={filters.sex ?? "all"}
            onChange={(e) => updateField("sex", e.target.value as GroupFilterSpec["sex"])}
            className="border border-atlantic/25 bg-paper/60 px-2.5 py-1.5 text-xs text-midnight"
          >
            <option value="all">All Sexes</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </label>

        <label className="flex flex-col gap-1 text-[11px]">
          <span className="font-mono uppercase tracking-wider text-atlantic/75">Age Stratum</span>
          <select
            aria-label={`${title} age stratum`}
            value={filters.ageBand ?? "all"}
            onChange={(e) => updateField("ageBand", e.target.value as GroupFilterSpec["ageBand"])}
            className="border border-atlantic/25 bg-paper/60 px-2.5 py-1.5 text-xs text-midnight"
          >
            <option value="all">All (incl. Missing)</option>
            <option value="Observed Only">Observed Age Only</option>
            <option value="Missing Age">Missing Age Only</option>
            <option value="Child (<=12)">Child (&lt;= 12 yr)</option>
            <option value="Older (>12)">Older (&gt; 12 yr)</option>
            <option value="Teen (13-18)">Teen (13–18)</option>
            <option value="Young Adult (19-35)">Young Adult (19–35)</option>
            <option value="Adult (36-55)">Adult (36–55)</option>
            <option value="Senior (56+)">Senior (56+)</option>
          </select>
        </label>

        <label className="flex flex-col gap-1 text-[11px]">
          <span className="font-mono uppercase tracking-wider text-atlantic/75">Embarked</span>
          <select
            aria-label={`${title} embarkation port`}
            value={filters.embarked ?? "all"}
            onChange={(e) => updateField("embarked", e.target.value as GroupFilterSpec["embarked"])}
            className="border border-atlantic/25 bg-paper/60 px-2.5 py-1.5 text-xs text-midnight"
          >
            <option value="all">All Ports</option>
            <option value="S">Southampton (S)</option>
            <option value="C">Cherbourg (C)</option>
            <option value="Q">Queenstown (Q)</option>
            <option value="Missing">Missing Port (n=2)</option>
          </select>
        </label>

        <label className="flex flex-col gap-1 text-[11px]">
          <span className="font-mono uppercase tracking-wider text-atlantic/75">Family Size</span>
          <select
            aria-label={`${title} family size`}
            value={filters.family ?? "all"}
            onChange={(e) => updateField("family", e.target.value as GroupFilterSpec["family"])}
            className="border border-atlantic/25 bg-paper/60 px-2.5 py-1.5 text-xs text-midnight"
          >
            <option value="all">All Family Sizes</option>
            <option value="Alone">Alone (1)</option>
            <option value="Small (2-4)">Small (2–4)</option>
            <option value="Large (5+)">Large (5+)</option>
          </select>
        </label>

        <label className="flex flex-col gap-1 text-[11px]">
          <span className="font-mono uppercase tracking-wider text-atlantic/75">Cabin Record</span>
          <select
            aria-label={`${title} cabin status`}
            value={filters.cabinStatus ?? "all"}
            onChange={(e) =>
              updateField("cabinStatus", e.target.value as GroupFilterSpec["cabinStatus"])
            }
            className="border border-atlantic/25 bg-paper/60 px-2.5 py-1.5 text-xs text-midnight"
          >
            <option value="all">All Records</option>
            <option value="Recorded">Recorded Cabin</option>
            <option value="Missing">Missing Cabin</option>
          </select>
        </label>
      </div>

      {n > 0 && ageMissingCount > 0 && (
        <p className="mt-3 font-mono text-[11px] text-atlantic/75">
          Missingness notice: {ageMissingCount} of {n} matching records omit recorded Age.
        </p>
      )}
    </div>
  );
}

export function Chapter03ComparisonLab({
  data,
  onInspectCustomEvidence,
}: Chapter03ComparisonLabProps) {
  const [groupAFilters, setGroupAFilters] = useState<GroupFilterSpec>(DEFAULT_A);
  const [groupBFilters, setGroupBFilters] = useState<GroupFilterSpec>(DEFAULT_B);
  const [activePresetId, setActivePresetId] = useState<string>("sex-overall");

  const activePreset: ComparisonPreset | undefined = data.presets.find(
    (p) => p.id === activePresetId,
  );

  const rowsA = useMemo(
    () => filterRecords(data.records, groupAFilters),
    [data.records, groupAFilters],
  );
  const rowsB = useMemo(
    () => filterRecords(data.records, groupBFilters),
    [data.records, groupBFilters],
  );
  const comparison = useMemo(() => compareCohorts(rowsA, rowsB), [rowsA, rowsB]);

  const applyPreset = (preset: ComparisonPreset) => {
    setGroupAFilters(preset.groupA.filters);
    setGroupBFilters(preset.groupB.filters);
    setActivePresetId(preset.id);
  };

  const labelA = activePreset ? activePreset.groupA.label : describeFilter("Group A", groupAFilters);
  const labelB = activePreset ? activePreset.groupB.label : describeFilter("Group B", groupBFilters);

  const handleOpenLiveEvidence = () => {
    const { groupA: a, groupB: b, fisherP, oddsRatio, orLow, orHigh, riskDiffPp, overlapCount, hasZeroCellCorrection } =
      comparison;
    const isEmpty = a.n === 0 || b.n === 0;
    onInspectCustomEvidence({
      id: "live-comparison",
      title: `Comparison Evidence: ${labelA} vs. ${labelB}`,
      formula:
        "Single-cohort 95% Wilson score CIs; Two-sample Difference (A − B) 95% Wald CI; Odds Ratio 95% Log-CI; Two-sided Fisher exact test",
      denominator: isEmpty
        ? "One or both filtered subgroups contain 0 rows."
        : `Disjoint contingency table [[${a.survived}, ${a.perished}], [${b.survived}, ${b.perished}]] across train.csv`,
      sample_size: a.n + b.n,
      metric_summary: isEmpty
        ? "Insufficient observations (empty cohort)."
        : `${labelA}: ${a.survived}/${a.n} (${(a.rate * 100).toFixed(2)}%, single-cohort Wilson CI ${(a.wilsonLow * 100).toFixed(1)}%–${(a.wilsonHigh * 100).toFixed(1)}%) vs. ${labelB}: ${b.survived}/${b.n} (${(b.rate * 100).toFixed(2)}%, single-cohort Wilson CI ${(b.wilsonLow * 100).toFixed(1)}%–${(b.wilsonHigh * 100).toFixed(1)}%). Difference (A − B) = ${riskDiffPp >= 0 ? "+" : ""}${riskDiffPp.toFixed(1)} pp (Wald CI [${comparison.rdLowPp.toFixed(1)}, ${comparison.rdHighPp.toFixed(1)}] pp); OR = ${oddsRatio.toFixed(2)} [${orLow.toFixed(2)}–${orHigh.toFixed(2)}]; Fisher p = ${formatPValue(fisherP)}.`,
      assumptions:
        "Fisher exact evaluates the hypergeometric null hypothesis of identical survival odds assuming independent, non-overlapping observations." +
        (hasZeroCellCorrection
          ? " A zero cell triggered Haldane-Anscombe (+0.5) continuity adjustment for the Odds Ratio."
          : ""),
      limitations:
        (overlapCount > 0
          ? `Caution: ${overlapCount} observations appear in both selections, violating independence. `
          : "") +
        "Subgroup differences capture historical, structural, and demographic patterns in the 891 labeled training sample—never direct isolated causation. Test split observations (n=418) carry no labels and are excluded.",
    });
  };

  // CI plot geometry
  const svgW = 560;
  const svgH = 148;
  const padL = 126;
  const padR = 48;
  const trackW = svgW - padL - padR;
  const xPos = (p: number) => padL + Math.max(0, Math.min(1, p)) * trackW;
  const baseLineX = xPos(data.dataset_scope.overall_survival_rate);

  const hasEmpty = comparison.groupA.n === 0 || comparison.groupB.n === 0;

  return (
    <section
      id="chapter-03"
      aria-labelledby="ch03-heading"
      className="border-b border-atlantic/20 bg-paper py-20 text-midnight sm:py-28"
    >
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <ScrollReveal>
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/50 pb-4">
            <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
              Chapter 03 · The Investigation
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setGroupAFilters(groupBFilters);
                  setGroupBFilters(groupAFilters);
                  setActivePresetId("custom");
                }}
                className="border border-atlantic/25 bg-ivory px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] text-atlantic hover:border-gold"
              >
                Swap A ↔ B
              </button>
              <button
                type="button"
                onClick={() => applyPreset(data.presets[0])}
                className="border border-atlantic/25 bg-ivory px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] text-atlantic hover:border-gold"
              >
                Reset
              </button>
            </div>
          </div>

          <div className="mt-8 max-w-3xl">
            <h2
              id="ch03-heading"
              className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
            >
              Were All Passengers Equally Likely to Survive?
            </h2>
            <p className="mt-4 text-base leading-relaxed text-midnight/85">
              Compare any two subgroups from the <strong>891 labeled training observations</strong>
              —or launch one of the curated questions below to test where aggregate averages conceal
              conditional patterns. All confidence intervals and two-sided Fisher exact tests update
              against the same verified statistical contract as our Python engine.
            </p>
          </div>
        </ScrollReveal>

        {/* Curated "Challenge the Obvious" Presets */}
        <div className="mt-8">
          <p className="mb-3 font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
            Curated Investigations · Challenge the Obvious
          </p>
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
            {data.presets.map((preset) => {
              const isSelected = preset.id === activePresetId;
              return (
                <button
                  key={preset.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => applyPreset(preset)}
                  className={`border p-3 text-left transition-all ${
                    isSelected
                      ? "border-midnight bg-midnight text-ivory shadow-sm"
                      : "border-atlantic/20 bg-ivory text-midnight hover:border-gold"
                  }`}
                >
                  <p
                    className={`font-mono text-[10px] uppercase tracking-wider ${
                      isSelected ? "text-gold" : "text-ocean"
                    }`}
                  >
                    Preset
                  </p>
                  <p className="mt-1 font-serif text-base font-medium leading-snug">
                    {preset.title}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Dual Cohort Filter Cards */}
        <div className="mt-8 grid gap-5 lg:grid-cols-2">
          <CohortControlCard
            title="Cohort A"
            accentClass="text-[#1F6A57]"
            markerSymbol="◆"
            filters={groupAFilters}
            n={comparison.groupA.n}
            survived={comparison.groupA.survived}
            ageMissingCount={comparison.groupA.ageMissingCount}
            onChange={(next) => {
              setGroupAFilters(next);
              setActivePresetId("custom");
            }}
          />
          <CohortControlCard
            title="Cohort B"
            accentClass="text-ocean"
            markerSymbol="●"
            filters={groupBFilters}
            n={comparison.groupB.n}
            survived={comparison.groupB.survived}
            ageMissingCount={comparison.groupB.ageMissingCount}
            onChange={(next) => {
              setGroupBFilters(next);
              setActivePresetId("custom");
            }}
          />
        </div>

        {/* Statistical Guardrail Banners */}
        {(hasEmpty || comparison.overlapCount > 0 || comparison.groupA.smallSampleWarning || comparison.groupB.smallSampleWarning) && (
          <div className="mt-5 space-y-2.5" role="status" aria-live="polite">
            {hasEmpty && (
              <div className="border-l-4 border-perished bg-ivory px-4 py-3 text-sm text-midnight">
                <strong>Empty Cohort Selection:</strong> At least one cohort matches{" "}
                <span className="font-mono">n = 0</span> observations in{" "}
                <code className="font-mono text-xs">train.csv</code>. Widen a filter to restore
                valid two-group comparison metrics.
              </div>
            )}
            {comparison.overlapCount > 0 && (
              <div className="border-l-4 border-gold bg-ivory px-4 py-3 text-sm text-midnight">
                <strong>Overlapping Groups Notice:</strong>{" "}
                <span className="font-mono">{comparison.overlapCount}</span> training passengers
                appear in <em>both</em> Cohort A and Cohort B. Formal two-sample hypothesis tests
                assume disjoint cohorts; adjust filters to isolate independent populations.
              </div>
            )}
            {!hasEmpty && (comparison.groupA.smallSampleWarning || comparison.groupB.smallSampleWarning) && (
              <div className="border-l-4 border-gold bg-ivory px-4 py-3 text-sm text-midnight">
                <strong>Small Sample Caution (n &lt; 15):</strong>{" "}
                {comparison.groupA.smallSampleWarning ? `Cohort A (n=${comparison.groupA.n})` : ""}
                {comparison.groupA.smallSampleWarning && comparison.groupB.smallSampleWarning ? " and " : ""}
                {comparison.groupB.smallSampleWarning ? `Cohort B (n=${comparison.groupB.n})` : ""} contains fewer
                than 15 records. Wide Wilson 95% confidence intervals limit generalization.
              </div>
            )}
          </div>
        )}

        {/* Quantitative Output & Wilson CI Visualization */}
        {!hasEmpty && (
          <div className="mt-6 border border-atlantic/20 bg-ivory p-6 sm:p-8">
            <p className="sr-only" role="status" aria-live="polite">
              Cohort A ({labelA}) n={comparison.groupA.n}, survival {(comparison.groupA.rate * 100).toFixed(1)}%; Cohort B ({labelB}) n={comparison.groupB.n}, survival {(comparison.groupB.rate * 100).toFixed(1)}%; Difference {comparison.riskDiffPp >= 0 ? "+" : ""}{comparison.riskDiffPp.toFixed(1)} pp, Fisher p={formatPValue(comparison.fisherP)}.
            </p>
            <div className="grid gap-8 lg:grid-cols-12 lg:items-center">
              {/* Custom Wilson 95% CI SVG Plot */}
              <div className="min-w-0 lg:col-span-7">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                  Single-Cohort Estimates · 95% Wilson Score CIs
                </p>
                <div className="mt-3 w-full min-w-0">
                  <svg
                    viewBox={`0 0 ${svgW} ${svgH}`}
                    className="h-auto w-full max-w-full"
                    role="img"
                    aria-label={`Survival comparison with 95% Wilson CIs: Cohort A ${(comparison.groupA.rate * 100).toFixed(1)}% vs Cohort B ${(comparison.groupB.rate * 100).toFixed(1)}%`}
                  >
                    {/* Axis ticks & vertical rules */}
                    {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
                      const x = xPos(tick);
                      return (
                        <g key={tick}>
                          <line
                            x1={x}
                            y1={16}
                            x2={x}
                            y2={116}
                            stroke="rgba(16,40,59,0.12)"
                            strokeWidth={1}
                          />
                          <text
                            x={x}
                            y={134}
                            textAnchor="middle"
                            className="fill-atlantic/75 font-mono text-[10px]"
                          >
                            {(tick * 100).toFixed(0)}%
                          </text>
                        </g>
                      );
                    })}

                    {/* Overall train baseline dashed line */}
                    <line
                      x1={baseLineX}
                      y1={12}
                      x2={baseLineX}
                      y2={120}
                      stroke="#C5A46D"
                      strokeDasharray="4 3"
                      strokeWidth={1.6}
                    />
                    <text
                      x={baseLineX}
                      y={10}
                      textAnchor="middle"
                      className="fill-ocean font-mono text-[9px]"
                    >
                      Train Baseline (38.4%)
                    </text>

                    {/* Cohort A whisker & diamond */}
                    <text
                      x={padL - 10}
                      y={49}
                      textAnchor="end"
                      className="fill-midnight font-sans text-[12px] font-semibold"
                    >
                      ◆ Cohort A (n={comparison.groupA.n})
                    </text>
                    <line
                      x1={xPos(comparison.groupA.wilsonLow)}
                      y1={45}
                      x2={xPos(comparison.groupA.wilsonHigh)}
                      y2={45}
                      stroke="#4C9A83"
                      strokeWidth={4}
                      strokeLinecap="round"
                    />
                    <polygon
                      points={`${xPos(comparison.groupA.rate)},38 ${xPos(comparison.groupA.rate) + 7},45 ${xPos(comparison.groupA.rate)},52 ${xPos(comparison.groupA.rate) - 7},45`}
                      fill="#091522"
                      stroke="#4C9A83"
                      strokeWidth={2}
                    />
                    <text
                      x={Math.min(xPos(comparison.groupA.wilsonHigh) + 8, svgW - 38)}
                      y={49}
                      className="fill-midnight font-mono text-[11px] font-semibold"
                    >
                      {(comparison.groupA.rate * 100).toFixed(1)}%
                    </text>

                    {/* Cohort B whisker & circle */}
                    <text
                      x={padL - 10}
                      y={94}
                      textAnchor="end"
                      className="fill-midnight font-sans text-[12px] font-semibold"
                    >
                      ● Cohort B (n={comparison.groupB.n})
                    </text>
                    <line
                      x1={xPos(comparison.groupB.wilsonLow)}
                      y1={90}
                      x2={xPos(comparison.groupB.wilsonHigh)}
                      y2={90}
                      stroke="#183D55"
                      strokeWidth={4}
                      strokeLinecap="round"
                    />
                    <circle
                      cx={xPos(comparison.groupB.rate)}
                      cy={90}
                      r={6}
                      fill="#F4EFE5"
                      stroke="#183D55"
                      strokeWidth={2.5}
                    />
                    <text
                      x={Math.min(xPos(comparison.groupB.wilsonHigh) + 8, svgW - 38)}
                      y={94}
                      className="fill-midnight font-mono text-[11px] font-semibold"
                    >
                      {(comparison.groupB.rate * 100).toFixed(1)}%
                    </text>
                  </svg>
                </div>
              </div>

              {/* Statistical Summary Ledger */}
              <div className="grid grid-cols-2 gap-4 border-t border-atlantic/15 pt-5 lg:col-span-5 lg:border-l lg:border-t-0 lg:pl-7 lg:pt-0">
                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-atlantic/75">
                    Between-Group Difference (A − B)
                  </p>
                  <p className="mt-1 font-serif text-3xl text-midnight">
                    {comparison.riskDiffPp >= 0 ? "+" : ""}
                    {comparison.riskDiffPp.toFixed(1)} pp
                  </p>
                  <p className="font-mono text-[11px] text-atlantic/75">
                    95% Wald CI [{comparison.rdLowPp.toFixed(1)}, {comparison.rdHighPp.toFixed(1)}] pp
                  </p>
                </div>

                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-atlantic/75">
                    Fisher Exact p
                  </p>
                  <p className="mt-1 font-serif text-3xl text-midnight">
                    {formatPValue(comparison.fisherP)}
                  </p>
                  <p className="font-mono text-[11px] text-atlantic/75">Two-sided exact test</p>
                </div>

                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-atlantic/75">
                    Odds Ratio (A / B)
                  </p>
                  <p className="mt-1 font-serif text-3xl text-midnight">
                    {comparison.oddsRatio >= 100
                      ? comparison.oddsRatio.toFixed(1)
                      : comparison.oddsRatio.toFixed(2)}
                  </p>
                  <p className="font-mono text-[11px] text-atlantic/75">
                    95% CI [{comparison.orLow.toFixed(2)}–{comparison.orHigh.toFixed(2)}]
                  </p>
                </div>

                <div className="flex flex-col justify-end">
                  <button
                    type="button"
                    onClick={handleOpenLiveEvidence}
                    className="w-full border border-midnight bg-midnight px-3 py-2.5 font-mono text-[11px] uppercase tracking-[0.14em] text-ivory transition-colors hover:border-gold hover:bg-atlantic"
                  >
                    Show Evidence &amp; Math
                  </button>
                </div>
              </div>
            </div>

            {/* Plain-English Narrative Synthesis */}
            <div className="mt-6 border-t border-gold/35 pt-5">
              {activePreset ? (
                <div className="space-y-2 text-sm leading-relaxed text-midnight/90">
                  <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-ocean">
                    Investigation Insight · {activePreset.title}
                  </p>
                  <p className="text-base text-midnight">{activePreset.narrative}</p>
                  <p className="border-l-2 border-gold pl-3 text-xs text-atlantic/85">
                    <strong>Statistical Caveat:</strong> {activePreset.caveat}
                  </p>
                </div>
              ) : (
                <div className="space-y-2 text-sm leading-relaxed text-midnight/90">
                  <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-ocean">
                    Custom Cohort Synthesis
                  </p>
                  <p className="text-base text-midnight">
                    Among the observed training records matching these selections,{" "}
                    <strong>{labelA}</strong> (n={comparison.groupA.n}) showed a{" "}
                    <strong>{(comparison.groupA.rate * 100).toFixed(1)}%</strong> survival
                    proportion compared with{" "}
                    <strong>{(comparison.groupB.rate * 100).toFixed(1)}%</strong> in{" "}
                    <strong>{labelB}</strong> (n={comparison.groupB.n})—an observed difference of{" "}
                    <strong>
                      {Math.abs(comparison.riskDiffPp).toFixed(1)} percentage points
                    </strong>{" "}
                    (Fisher exact p = {formatPValue(comparison.fisherP)}).
                  </p>
                  <p className="text-xs text-atlantic/80">
                    Remember: observational differences highlight group-level patterns in historical
                    records and do not establish single-factor causality; inspect confounding traits
                    such as passenger class and recorded sex before generalizing.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
