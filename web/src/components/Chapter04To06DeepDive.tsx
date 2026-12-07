"use client";

import React, { useState } from "react";
import type { AtlanticArchivePayload, LowessCurve } from "@/lib/types";
import { ClaimVerificationBadge } from "./ClaimVerificationBadge";
import { ScrollReveal } from "./ScrollReveal";

interface Chapter04To06DeepDiveProps {
  data: AtlanticArchivePayload;
  onOpenEvidence: (key: string) => void;
}

export function Chapter04To06DeepDive({ data, onOpenEvidence }: Chapter04To06DeepDiveProps) {
  const { human_divide, age_paradox, family_and_networks } = data;

  const [ageView, setAgeView] = useState<"sex" | "male_class" | "female_class">("sex");
  const [familyView, setFamilyView] = useState<"size" | "network">("size");

  const activeLowessCurves: LowessCurve[] = (() => {
    if (ageView === "sex") {
      return age_paradox.lowess_curves.filter((c) => c.id.startsWith("sex_"));
    }
    if (ageView === "male_class") {
      return age_paradox.lowess_curves.filter((c) => c.id.startsWith("male_"));
    }
    return age_paradox.lowess_curves.filter((c) => c.id.startsWith("female_"));
  })();

  const curveColors: Record<string, string> = {
    sex_female: "#4C9A83",
    sex_male: "#C05D4B",
    male_1: "#183D55",
    male_2: "#C5A46D",
    male_3: "#C05D4B",
    female_1: "#4C9A83",
    female_2: "#2C5E80",
    female_3: "#C5A46D",
  };

  // LOWESS SVG coordinate helpers (age 0..80, prob 0..1)
  const lowW = 640;
  const lowH = 306;
  const lowPadL = 48;
  const lowPadR = 24;
  const lowPadT = 24;
  const lowPadB = 52;
  const xAge = (age: number) => lowPadL + (Math.min(80, Math.max(0, age)) / 80) * (lowW - lowPadL - lowPadR);
  const yProb = (prob: number) =>
    lowH - lowPadB - Math.min(1, Math.max(0, prob)) * (lowH - lowPadT - lowPadB);

  const buildPolyline = (points: { age: number; prob: number }[]) =>
    points.map((pt) => `${xAge(pt.age).toFixed(1)},${yProb(pt.prob).toFixed(1)}`).join(" ");

  // Boy vs >12 males & girls confounding key strata
  const boysC2 = age_paradox.child_vs_older_strata.find(
    (s) => s.pclass === 2 && s.sex === "male" && s.age_band === "Child (<=12)",
  );
  const menC2 = age_paradox.child_vs_older_strata.find(
    (s) => s.pclass === 2 && s.sex === "male" && s.age_band === "Older (>12)",
  );
  const boysC3 = age_paradox.child_vs_older_strata.find(
    (s) => s.pclass === 3 && s.sex === "male" && s.age_band === "Child (<=12)",
  );
  const girlsC3 = age_paradox.child_vs_older_strata.find(
    (s) => s.pclass === 3 && s.sex === "female" && s.age_band === "Child (<=12)",
  );

  // Family size SVG chart coordinates
  const famW = 640;
  const famH = 260;
  const famPadL = 48;
  const famPadR = 24;
  const famPadT = 22;
  const famPadB = 48;
  const famCurve = family_and_networks.family_size_curve;
  const xFam = (idx: number) =>
    famPadL + ((idx + 0.5) / Math.max(1, famCurve.length)) * (famW - famPadL - famPadR);
  const yFam = (rate: number) =>
    famH - famPadB - Math.min(1, Math.max(0, rate)) * (famH - famPadT - famPadB);

  return (
    <>
      {/* CHAPTER 04 · THE HUMAN DIVIDE */}
      <section
        id="chapter-04"
        aria-labelledby="ch04-heading"
        className="border-b border-gold/30 bg-midnight py-20 text-ivory sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/25 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
                Chapter 04 · The Human Divide
              </p>
              <button
                type="button"
                onClick={() => onOpenEvidence("sex_and_class")}
                className="border border-gold/45 bg-atlantic px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] text-champagne transition-colors hover:border-gold hover:bg-ocean"
              >
                Inspect Odds Ratio Math
              </button>
            </div>

            <div className="mt-10 max-w-3xl">
              <h2
                id="ch04-heading"
                className="font-serif text-4xl font-medium leading-[1.1] text-ivory sm:text-5xl"
              >
                Sex Divided Survival Most Sharply — Yet Class Rewrote the Odds Inside Every Stratum.
              </h2>
              <p className="mt-5 text-base leading-relaxed text-ivory/85 sm:text-[17px]">
                Across the 891 labeled training rows, recorded female survival stood at{" "}
                <strong className="text-survived">74.2%</strong> versus{" "}
                <strong className="text-perishedDark">18.9%</strong> among men—a marginal separation
                often summarized in a single sentence. Yet cross-stratifying by passenger class
                reveals a steep gradient within both sexes: 1st- and 2nd-class women exceeded 92%,
                whereas 3rd-class women recorded exact parity with a coin toss (
                <strong className="font-mono text-champagne">50.0%</strong>, n=144), and men fell
                from 36.9% in 1st Class down to 13.5% in 3rd Class.
              </p>
            </div>

            {/* 3x2 Pclass x Sex Interaction Matrix */}
            <div className="mt-10 grid gap-8 lg:grid-cols-12 lg:items-start">
              <div className="min-w-0 lg:col-span-7">
                <p className="mb-3 font-mono text-[11px] uppercase tracking-[0.18em] text-gold">
                  Stratified Survival Matrix · Single-Cohort 95% Wilson CIs (n = 891)
                </p>
                <div className="grid gap-3 sm:grid-cols-2">
                  {human_divide.cells.map((cell) => {
                    const pct = (cell.survival_rate * 100).toFixed(1);
                    const ciLo = (cell.wilson_low * 100).toFixed(1);
                    const ciHi = (cell.wilson_high * 100).toFixed(1);
                    const highSurv = cell.survival_rate >= 0.5;
                    return (
                      <div
                        key={cell.label}
                        className="border border-gold/30 bg-atlantic/80 p-4 transition-colors hover:border-gold/70"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-serif text-lg text-ivory">{cell.label}</span>
                          <span
                            className={`font-mono text-xl font-semibold ${
                              highSurv ? "text-survived" : "text-perishedDark"
                            }`}
                          >
                            {pct}%
                          </span>
                        </div>
                        <p className="mt-1 font-mono text-[11px] text-slateMuted">
                          {cell.survived} survived / {cell.n} rows · 95% Wilson CI [{ciLo}%, {ciHi}%]
                        </p>

                        {/* CI visual track */}
                        <div
                          className="relative mt-3 h-3 w-full border border-ivory/15 bg-midnight"
                          aria-label={`${cell.label} survival ${pct}%, 95% Wilson CI ${ciLo}% to ${ciHi}%`}
                        >
                          <div
                            className={`h-full ${highSurv ? "bg-survived/45" : "bg-perished/45"}`}
                            style={{ width: `${cell.survival_rate * 100}%` }}
                          />
                          <div
                            className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-champagne"
                            style={{
                              left: `${cell.wilson_low * 100}%`,
                              width: `${Math.max(1.5, (cell.wilson_high - cell.wilson_low) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Within-Class Female vs Male OR Ledger */}
              <div className="min-w-0 border border-gold/30 bg-atlantic/60 p-6 lg:col-span-5">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-gold">
                  Within-Class Female vs. Male Odds Ratios
                </p>
                <div className="mt-4 divide-y divide-gold/15">
                  {human_divide.within_class_ors.map((row) => (
                    <div key={row.stratum} className="py-3.5 first:pt-0 last:pb-0">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="font-serif text-lg text-champagne">{row.stratum}</span>
                        <span className="font-mono text-sm font-semibold text-survived">
                          OR = {row.odds_ratio.toFixed(2)}
                        </span>
                      </div>
                      <p className="mt-1 font-mono text-[11px] text-ivory/80">
                        Risk gap: +{row.risk_diff_pp.toFixed(1)} pp · 95% Log-CI [{row.or_ci95[0].toFixed(1)},{" "}
                        {row.or_ci95[1].toFixed(1)}]
                      </p>
                      <p className="font-mono text-[10px] text-slateMuted">
                        Two-sided Fisher q = {row.bh_fdr_q.toExponential(2)} (BH-FDR adjusted)
                      </p>
                    </div>
                  ))}
                </div>
                <p className="mt-5 border-t border-gold/20 pt-3 text-xs leading-relaxed text-slateMuted">
                  Notice how the female-to-male odds ratio collapses by an order of magnitude—from{" "}
                  <strong className="text-ivory">
                    OR = {human_divide.within_class_ors[0]?.odds_ratio.toFixed(2) ?? "51.90"}
                  </strong>{" "}
                  in 1st Class down to{" "}
                  <strong className="text-ivory">
                    OR = {human_divide.within_class_ors[2]?.odds_ratio.toFixed(2) ?? "6.38"}
                  </strong>{" "}
                  in 3rd Class—showing that ticket
                  tier and sex interact multiplicatively rather than acting as isolated switches.
                </p>
              </div>
            </div>

            <ClaimVerificationBadge spec={human_divide.claim_verification} theme="dark" chapterCode="04" />
          </ScrollReveal>
        </div>
      </section>

      {/* CHAPTER 05 · THE AGE PARADOX */}
      <section
        id="chapter-05"
        aria-labelledby="ch05-heading"
        className="border-b border-atlantic/15 bg-ivory py-20 text-midnight sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/40 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
                Chapter 05 · The Age Paradox
              </p>
              <button
                type="button"
                onClick={() => onOpenEvidence("age_nonlinearity")}
                className="border border-atlantic/25 bg-paper px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] text-atlantic transition-colors hover:border-gold hover:bg-champagne/40"
              >
                Inspect Age Test Math
              </button>
            </div>

            <div className="mt-10 grid gap-10 lg:grid-cols-12 lg:items-start">
              <div className="min-w-0 lg:col-span-5">
                <h2
                  id="ch05-heading"
                  className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
                >
                  Why Global Age Looks Irrelevant — Until You Look at Boys Under 12.
                </h2>
                <p className="mt-5 text-base leading-relaxed text-midnight/85">
                  Testing observed age globally yields a flat non-significant rank test (
                  <strong className="font-mono">
                    Mann-Whitney p = {age_paradox.global_mw_p.toFixed(4)}
                  </strong>
                  , |Spearman| = {age_paradox.age_abs_spearman.toFixed(3)}, n={age_paradox.observed_n}{" "}
                  excluding {age_paradox.missing_n} missing rows). Yet mutual information detects
                  hidden signal because male survival undergoes a cliff-edge transition around age
                  12—a step lost inside linear averages.
                </p>

                {/* Crucial Falsification Boxes */}
                <div className="mt-6 space-y-3">
                  {boysC2 && menC2 && (
                    <div className="border-l-4 border-survived bg-paper p-4 text-sm">
                      <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-ocean">
                        2nd-Class Male Cliff
                      </p>
                      <p className="mt-1 font-medium text-midnight">
                        Boys &le;12: {(boysC2.survival_rate * 100).toFixed(1)}% ({boysC2.survived}/
                        {boysC2.n}) vs. Males &gt;12: {(menC2.survival_rate * 100).toFixed(1)}% (
                        {menC2.survived}/{menC2.n})
                      </p>
                      <p className="mt-1 text-xs text-atlantic/80">
                        In 3rd Class, even boys &le;12 dropped to{" "}
                        {boysC3 ? `${(boysC3.survival_rate * 100).toFixed(1)}% (${boysC3.survived}/${boysC3.n})` : "36.0%"}.
                      </p>
                    </div>
                  )}

                  {girlsC3 && (
                    <div className="border-l-4 border-gold bg-paper p-4 text-sm">
                      <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-ocean">
                        Confounding Caught: Female Children &le;12
                      </p>
                      <p className="mt-1 text-midnight/90">
                        Across all classes combined, girls &le;12 appear at 59.4% (19/32)—lower than
                        older women (77.7%, 178/229). Disaggregating explains why:{" "}
                        <strong>23 of 32 young girls traveled in 3rd Class</strong> ({girlsC3.survived}
                        /{girlsC3.n} survived, {(girlsC3.survival_rate * 100).toFixed(1)}%), whereas
                        8 of 9 in 1st/2nd Class survived.
                      </p>
                    </div>
                  )}
                </div>
              </div>

              {/* Interactive LOWESS it=0 Curve Explorer */}
              <div className="min-w-0 border border-atlantic/20 bg-paper p-5 sm:p-6 lg:col-span-7">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                      Nonparametric LOWESS (frac=0.60, it=0) · Observed Age (n=714)
                    </p>
                    <p className="mt-0.5 text-xs text-atlantic/75">
                      Vertical gold guide marks the empirically critical age &le;12 threshold.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-1.5" role="group" aria-label="LOWESS curve view selector">
                    {[
                      { id: "sex", label: "By Sex" },
                      { id: "male_class", label: "Males by Class" },
                      { id: "female_class", label: "Females by Class" },
                    ].map((tab) => (
                      <button
                        key={tab.id}
                        type="button"
                        aria-pressed={ageView === tab.id}
                        onClick={() => setAgeView(tab.id as "sex" | "male_class" | "female_class")}
                        className={`border px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.12em] transition-colors ${
                          ageView === tab.id
                            ? "border-midnight bg-midnight text-champagne"
                            : "border-atlantic/25 bg-ivory text-atlantic hover:border-gold"
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="mt-4 w-full min-w-0">
                  <svg
                    viewBox={`0 0 ${lowW} ${lowH}`}
                    className="h-auto w-full max-w-full"
                    role="img"
                    aria-label="Smoothed LOWESS survival probability across observed passenger age"
                  >
                    {/* Y grid lines */}
                    {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
                      const y = yProb(tick);
                      return (
                        <g key={tick}>
                          <line
                            x1={lowPadL}
                            y1={y}
                            x2={lowW - lowPadR}
                            y2={y}
                            stroke="rgba(16,40,59,0.12)"
                            strokeWidth={1}
                          />
                          <text
                            x={lowPadL - 8}
                            y={y + 4}
                            textAnchor="end"
                            className="fill-atlantic/80 font-mono text-[10px]"
                          >
                            {(tick * 100).toFixed(0)}%
                          </text>
                        </g>
                      );
                    })}

                    {/* X ticks */}
                    {[0, 12, 20, 35, 50, 65, 80].map((ageTick) => {
                      const x = xAge(ageTick);
                      return (
                        <g key={ageTick}>
                          <line
                            x1={x}
                            y1={lowPadT}
                            x2={x}
                            y2={lowH - lowPadB}
                            stroke={ageTick === 12 ? "#C5A46D" : "rgba(16,40,59,0.08)"}
                            strokeWidth={ageTick === 12 ? 1.8 : 1}
                            strokeDasharray={ageTick === 12 ? "5 3" : undefined}
                          />
                          <text
                            x={x}
                            y={lowH - 28}
                            textAnchor="middle"
                            className={`font-mono text-[10px] ${
                              ageTick === 12 ? "fill-midnight font-bold" : "fill-atlantic/75"
                            }`}
                          >
                            {ageTick === 12 ? "12 yr" : ageTick}
                          </text>
                        </g>
                      );
                    })}

                    {/* Annotation for Age=12 */}
                    <text
                      x={xAge(12) + 5}
                      y={lowPadT + 12}
                      className="fill-ocean font-mono text-[9px] font-semibold"
                    >
                      Age &le; 12 Threshold
                    </text>

                    {/* LOWESS polylines */}
                    {activeLowessCurves.map((curve) => {
                      const color = curveColors[curve.id] ?? "#183D55";
                      const lastPt = curve.points[curve.points.length - 1];
                      return (
                        <g key={curve.id}>
                          <polyline
                            fill="none"
                            stroke={color}
                            strokeWidth={3}
                            strokeLinejoin="round"
                            strokeLinecap="round"
                            points={buildPolyline(curve.points)}
                          />
                          {curve.points.map((pt, idx) =>
                            idx % 3 === 0 ? (
                              <circle
                                key={`${curve.id}-${pt.age}`}
                                cx={xAge(pt.age)}
                                cy={yProb(pt.prob)}
                                r={3}
                                fill="#F4EFE5"
                                stroke={color}
                                strokeWidth={1.8}
                              />
                            ) : null,
                          )}
                          {lastPt && (
                            <circle
                              cx={xAge(lastPt.age)}
                              cy={yProb(lastPt.prob)}
                              r={4}
                              fill={color}
                            />
                          )}
                        </g>
                      );
                    })}

                    <text
                      x={(lowPadL + (lowW - lowPadR)) / 2}
                      y={lowH - 6}
                      textAnchor="middle"
                      className="fill-atlantic/70 font-mono text-[10px]"
                    >
                      Recorded Passenger Age (Years · 177 Missing Rows Excluded)
                    </text>
                  </svg>
                </div>

                {/* Curve legend */}
                <div className="mt-3 flex flex-wrap gap-4 border-t border-atlantic/15 pt-3 font-mono text-[11px]">
                  {activeLowessCurves.map((c) => (
                    <span key={c.id} className="inline-flex items-center gap-2 text-midnight">
                      <span
                        className="inline-block h-2.5 w-5"
                        style={{ backgroundColor: curveColors[c.id] ?? "#183D55" }}
                      />
                      {c.label} (n={c.n})
                    </span>
                  ))}
                </div>
              </div>
            </div>

            <ClaimVerificationBadge spec={age_paradox.claim_verification} theme="light" chapterCode="05" />
          </ScrollReveal>
        </div>
      </section>

      {/* CHAPTER 06 · THE FAMILY EQUATION & SHARED TICKET NETWORK */}
      <section
        id="chapter-06"
        aria-labelledby="ch06-heading"
        className="border-b border-atlantic/15 bg-paper py-20 text-midnight sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/50 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
                Chapter 06 · The Family Equation &amp; Shared-Ticket Network
              </p>
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Chapter 06 analysis mode">
                <button
                  type="button"
                  aria-pressed={familyView === "size"}
                  onClick={() => setFamilyView("size")}
                  className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                    familyView === "size"
                      ? "border-midnight bg-midnight text-champagne"
                      : "border-atlantic/25 bg-ivory text-atlantic hover:border-gold"
                  }`}
                >
                  Family Size Curve
                </button>
                <button
                  type="button"
                  aria-pressed={familyView === "network"}
                  onClick={() => setFamilyView("network")}
                  className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                    familyView === "network"
                      ? "border-midnight bg-midnight text-champagne"
                      : "border-atlantic/25 bg-ivory text-atlantic hover:border-gold"
                  }`}
                >
                  Shared-Ticket Network (500x Perm)
                </button>
              </div>
            </div>

            <div className="mt-10 max-w-3xl">
              <h2
                id="ch06-heading"
                className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
              >
                Passengers Rarely Perished or Survived Alone: Shared Tickets Bound Destinies Together.
              </h2>
              <p className="mt-4 text-base leading-relaxed text-midnight/85">
                Small kin groups of 2–4 people recorded higher survival (57.9%, n=292) than solo travelers
                (30.4%, n=537), before dropping steeply at family size 5+ (16.1%, n=62). Yet two
                forces intertwine here: larger families were heavily concentrated in 3rd Class
                (77.3%–100.0% per size bin; 87.1% (54/62) overall), AND co-travelers sharing a ticket string displayed strong
                outcome clustering far above random chance.
              </p>
            </div>

            {familyView === "size" ? (
              <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-start">
                <div className="min-w-0 border border-atlantic/20 bg-ivory p-5 sm:p-6 lg:col-span-8">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    Survival Rate &amp; 95% Wilson CIs by Recorded Family Size (SibSp + Parch + 1)
                  </p>
                  <div className="mt-3 w-full min-w-0">
                    <svg
                      viewBox={`0 0 ${famW} ${famH}`}
                      className="h-auto w-full max-w-full"
                      role="img"
                      aria-label="Family size survival curve with 95% Wilson confidence whiskers"
                    >
                      {[0, 0.25, 0.5, 0.75, 1.0].map((t) => (
                        <g key={t}>
                          <line
                            x1={famPadL}
                            y1={yFam(t)}
                            x2={famW - famPadR}
                            y2={yFam(t)}
                            stroke="rgba(16,40,59,0.12)"
                          />
                          <text
                            x={famPadL - 8}
                            y={yFam(t) + 4}
                            textAnchor="end"
                            className="fill-atlantic/75 font-mono text-[10px]"
                          >
                            {(t * 100).toFixed(0)}%
                          </text>
                        </g>
                      ))}

                      {/* Polyline */}
                      <polyline
                        fill="none"
                        stroke="#183D55"
                        strokeWidth={2.5}
                        points={famCurve
                          .map((pt, idx) => `${xFam(idx).toFixed(1)},${yFam(pt.survival_rate).toFixed(1)}`)
                          .join(" ")}
                      />

                      {famCurve.map((pt, idx) => {
                        const x = xFam(idx);
                        const y = yFam(pt.survival_rate);
                        const yLo = yFam(pt.wilson_low);
                        const yHi = yFam(pt.wilson_high);
                        return (
                          <g key={pt.family_size}>
                            <line
                              x1={x}
                              y1={yLo}
                              x2={x}
                              y2={yHi}
                              stroke="#C5A46D"
                              strokeWidth={2.5}
                            />
                            <circle
                              cx={x}
                              cy={y}
                              r={5}
                              fill={pt.family_size >= 2 && pt.family_size <= 4 ? "#4C9A83" : "#C05D4B"}
                              stroke="#091522"
                              strokeWidth={1.5}
                            />
                            <text
                              x={x}
                              y={famH - 22}
                              textAnchor="middle"
                              className="fill-midnight font-mono text-[11px] font-semibold"
                            >
                              Size {pt.family_size}
                            </text>
                            <text
                              x={x}
                              y={famH - 7}
                              textAnchor="middle"
                              className="fill-atlantic/70 font-mono text-[9px]"
                            >
                              n={pt.n}
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                  </div>
                </div>

                {/* Class-stratified small-N caution ledger */}
                <div className="min-w-0 border border-atlantic/20 bg-ivory p-5 sm:p-6 lg:col-span-4">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    Within-Class Family Breakdown
                  </p>
                  <div className="mt-4 space-y-2.5 text-xs">
                    {family_and_networks.family_by_pclass.map((item) => (
                      <div
                        key={`${item.pclass}-${item.family_group}`}
                        className="flex items-center justify-between border-b border-atlantic/10 pb-2"
                      >
                        <div>
                          <span className="font-semibold text-midnight">
                            P{item.pclass} · {item.family_group}
                          </span>
                          <span className="ml-1.5 font-mono text-[10px] text-atlantic/70">
                            (n={item.n})
                          </span>
                        </div>
                        <span className="font-mono font-semibold text-ocean">
                          {(item.survival_rate * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                  <p className="mt-4 border-l-2 border-perished pl-3 text-xs leading-relaxed text-midnight/85">
                    <strong>Tiny-N Alert:</strong> &ldquo;P2 Large (5+) = 100.0%&rdquo; comes from{" "}
                    <span className="font-mono">n = 2</span> training passengers only (Wilson CI
                    34.2%–100%). Large-family collapse above 4 reflects heavy 3rd-class concentration
                    (77.3%–100.0% per size bin; 87.1% (54/62) overall).
                  </p>
                </div>
              </div>
            ) : (
              <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-start">
                <div className="min-w-0 border border-atlantic/20 bg-ivory p-6 lg:col-span-7">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    NetworkX Shared-Ticket Permutation Test ({family_and_networks.network_metrics.n_multi_components_train}{" "}
                    Train Groups · {family_and_networks.network_metrics.passengers_in_multi_components} Pax)
                  </p>

                  <div className="mt-5 space-y-5">
                    <div>
                      <div className="flex justify-between font-mono text-xs text-midnight">
                        <span>Observed Unanimous Group Outcome Rate</span>
                        <span className="font-semibold text-[#1F6A57]">
                          {(family_and_networks.network_metrics.actual_unanimous_rate * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1.5 h-6 w-full bg-paper">
                        <div
                          className="h-full bg-survived"
                          style={{
                            width: `${family_and_networks.network_metrics.actual_unanimous_rate * 100}%`,
                          }}
                        />
                      </div>
                    </div>

                    {typeof family_and_networks.network_metrics.stratified_perm_unanimous_mean === "number" && (
                      <div>
                        <div className="flex justify-between font-mono text-xs text-midnight">
                          <span>Pclass &times; Sex Conditioned Null (1,000&times; Permutations)</span>
                          <span className="font-semibold text-atlantic">
                            {(family_and_networks.network_metrics.stratified_perm_unanimous_mean * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-1.5 h-6 w-full bg-paper">
                          <div
                            className="h-full bg-gold"
                            style={{
                              width: `${family_and_networks.network_metrics.stratified_perm_unanimous_mean * 100}%`,
                            }}
                          />
                        </div>
                      </div>
                    )}

                    <div>
                      <div className="flex justify-between font-mono text-xs text-midnight">
                        <span>Unconditional Null Baseline (500&times; Permutations)</span>
                        <span className="font-semibold text-atlantic">
                          {(family_and_networks.network_metrics.random_perm_unanimous_mean * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1.5 h-6 w-full bg-paper">
                        <div
                          className="h-full bg-neutralData"
                          style={{
                            width: `${family_and_networks.network_metrics.random_perm_unanimous_mean * 100}%`,
                          }}
                        />
                      </div>
                    </div>
                  </div>

                  <div className="mt-6 grid grid-cols-3 gap-4 border-t border-atlantic/15 pt-4 font-mono text-xs">
                    <div>
                      <span className="block text-[10px] uppercase text-atlantic/75">
                        Stratified Perm p
                      </span>
                      <strong className="mt-0.5 block text-lg text-midnight">
                        &lt; 0.001
                      </strong>
                    </div>
                    <div>
                      <span className="block text-[10px] uppercase text-atlantic/75">
                        Assortativity r
                      </span>
                      <strong className="mt-0.5 block text-lg text-midnight">
                        {family_and_networks.network_metrics.survival_assortativity.toFixed(4)}
                      </strong>
                    </div>
                    <div>
                      <span className="block text-[10px] uppercase text-atlantic/75">
                        Mixed-Sex Groups
                      </span>
                      <strong className="mt-0.5 block text-lg text-midnight">
                        {family_and_networks.network_metrics.mixed_sex_groups ?? 85} /{" "}
                        {family_and_networks.network_metrics.n_multi_components_train}
                      </strong>
                    </div>
                  </div>
                </div>

                <div className="min-w-0 border border-atlantic/20 bg-ivory p-6 lg:col-span-5">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    Unanimity by Shared-Ticket Component Size
                  </p>
                  <div className="mt-4 divide-y divide-atlantic/10 text-xs">
                    {family_and_networks.network_metrics.component_summary.map((comp) => (
                      <div key={comp.size_in_train} className="flex items-center justify-between py-2.5">
                        <span>
                          <strong>Size {comp.size_in_train}</strong>{" "}
                          <span className="font-mono text-atlantic/70">
                            ({comp.n_groups} groups)
                          </span>
                        </span>
                        <span className="font-mono">
                          Mean {(comp.mean_survival * 100).toFixed(1)}% ·{" "}
                          <strong className="text-ocean">
                            {(comp.unanimous_rate * 100).toFixed(1)}% unanimous
                          </strong>
                        </span>
                      </div>
                    ))}
                  </div>
                  <p className="mt-4 border-l-2 border-gold pl-3 text-xs leading-relaxed text-atlantic/85">
                    Because shared-ticket passengers share outcomes across 63.4% of train components,
                    naive random train/test splits leak household targets across folds unless grouped
                    by Ticket/Surname.
                  </p>
                </div>
              </div>
            )}

            <ClaimVerificationBadge
              spec={family_and_networks.claim_verification}
              theme="light"
              chapterCode="06"
            />
          </ScrollReveal>
        </div>
      </section>
    </>
  );
}
