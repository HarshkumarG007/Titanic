"use client";

import React, { useState } from "react";
import type { AtlanticArchivePayload } from "@/lib/types";
import { ClaimVerificationBadge } from "./ClaimVerificationBadge";
import { ScrollReveal } from "./ScrollReveal";

interface Chapter07To09Props {
  data: AtlanticArchivePayload;
}

export function Chapter07To09ParadoxAndLimits({ data }: Chapter07To09Props) {
  const { fare_paradox, hidden_structure, missing_evidence } = data;

  const [selectedClass, setSelectedClass] = useState<1 | 2 | 3>(3);
  const [simpsonView, setSimpsonView] = useState<"marginal" | "stratified" | "omnibus">("stratified");
  const [missingVar, setMissingVar] = useState<"Age" | "Cabin">("Age");

  const classQuartiles = fare_paradox.within_pclass_quartiles.filter(
    (q) => q.pclass === selectedClass,
  );
  const classMwP = classQuartiles[0]?.within_class_mw_p ?? 1.0;

  const filteredMissing = missing_evidence.within_class_missingness.filter(
    (m) => m.variable === missingVar,
  );

  const portLabels: Record<string, string> = {
    C: "Cherbourg (C)",
    Q: "Queenstown (Q)",
    S: "Southampton (S)",
  };

  return (
    <>
      {/* CHAPTER 07 · THE PRICE OF SURVIVAL */}
      <section
        id="chapter-07"
        aria-labelledby="ch07-heading"
        className="border-b border-gold/30 bg-atlantic py-20 text-ivory sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/25 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
                Chapter 07 · The Price of Survival
              </p>
              <span className="font-mono text-[11px] text-slateMuted">
                Raw Fare Skewness = {fare_paradox.raw_fare_skewness} · Normalized by TicketGroupSize
              </span>
            </div>

            <div className="mt-10 grid gap-10 lg:grid-cols-12 lg:items-start">
              <div className="min-w-0 lg:col-span-5">
                <h2
                  id="ch07-heading"
                  className="font-serif text-4xl font-medium leading-[1.1] text-ivory sm:text-5xl"
                >
                  Did Higher Ticket Prices Buy Survival — Or Mask Who Bought Group Tickets?
                </h2>
                <p className="mt-5 text-base leading-relaxed text-ivory/85">
                  In <code className="font-mono text-xs text-champagne">train.csv</code>, raw ticket{" "}
                  <code className="font-mono text-xs text-champagne">Fare</code> records the{" "}
                  <em>total booking sum</em> rather than per-berth cost—creating extreme right skew (
                  {fare_paradox.raw_fare_skewness}). Dividing by{" "}
                  <code className="font-mono text-xs text-champagne">TicketGroupSize</code> yields
                  per-person fare. Inside 1st and 2nd Class, higher per-person quartiles barely move
                  survival once class is fixed. In 3rd Class, an astonishing inversion appears: the
                  priciest quartile (Q4, £8.05) survived far <em>less</em> often than the cheapest
                  quartile (Q1, £5.30).
                </p>

                {/* Within-class selector */}
                <div className="mt-6 border border-gold/30 bg-midnight/70 p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] uppercase tracking-[0.16em] text-gold">
                      Select Passenger Class
                    </span>
                    <div className="flex gap-1.5" role="group" aria-label="Select passenger class for fare quartiles">
                      {([1, 2, 3] as const).map((cls) => (
                        <button
                          key={cls}
                          type="button"
                          aria-pressed={selectedClass === cls}
                          onClick={() => setSelectedClass(cls)}
                          className={`border px-2.5 py-1 font-mono text-[11px] uppercase transition-colors ${
                            selectedClass === cls
                              ? "border-gold bg-gold text-midnight"
                              : "border-ivory/25 bg-atlantic text-ivory hover:border-gold"
                          }`}
                        >
                          Class {cls}
                        </button>
                      ))}
                    </div>
                  </div>

                  <p className="mt-3 font-mono text-[11px] text-slateMuted">
                    Within-Class {selectedClass} Mann-Whitney p ={" "}
                    <strong className="text-champagne">{classMwP.toFixed(4)}</strong>
                  </p>

                  <div className="mt-4 space-y-3">
                    {classQuartiles.map((q) => (
                      <div key={q.quartile} className="text-xs">
                        <div className="flex justify-between font-mono">
                          <span className="text-ivory">
                            {q.quartile} · med £{q.median_fare_pp.toFixed(2)} (n={q.n})
                          </span>
                          <span className="font-semibold text-champagne">
                            {(q.survival_rate * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="relative mt-1 h-2.5 w-full bg-atlantic">
                          <div
                            className="h-full bg-survived/75"
                            style={{ width: `${q.survival_rate * 100}%` }}
                          />
                        </div>
                        <p className="mt-0.5 font-mono text-[10px] text-slateMuted">
                          95% Wilson CI [{(q.wilson_low * 100).toFixed(1)}%,{" "}
                          {(q.wilson_high * 100).toFixed(1)}%]
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Class-3 Q1..Q4 Inversion Decomposition */}
              <div className="min-w-0 border border-gold/30 bg-midnight/75 p-5 sm:p-7 lg:col-span-7">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-gold">
                  Deconstructing the 3rd-Class Per-Person Fare Inversion (n = 491)
                </p>
                <p className="mt-2 text-xs leading-relaxed text-slateMuted">
                  Why did 3rd-class passengers paying £8.05 (Q4) perish more often than those paying
                  £5.30 (Q1)? Because Q1 represents discounted shared family/group bookings
                  (83.7% shared tickets, only 18.7% solo adult men), whereas Q4 captures single full-fare
                  berths bought predominantly by unaccompanied adult men (67.5% solo adult men).
                </p>
                {fare_paradox.manifest_divisor_note && (
                  <p className="mt-2.5 border-l-2 border-gold pl-3 text-[11px] leading-relaxed text-champagne/90">
                    {fare_paradox.manifest_divisor_note}
                  </p>
                )}

                <div className="mt-6 space-y-4">
                  {fare_paradox.class3_inversion.map((row) => (
                    <div
                      key={row.quartile}
                      className="border border-gold/20 bg-atlantic/60 p-4"
                    >
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="font-serif text-lg text-ivory">
                          {row.quartile}{" "}
                          <span className="font-mono text-xs text-champagne">
                            (Median £{row.median_fare_pp.toFixed(2)} · n={row.n})
                          </span>
                        </span>
                        <span className="font-mono text-sm font-semibold text-survived">
                          {(row.survival_rate * 100).toFixed(1)}% survived
                        </span>
                      </div>

                      <div className="mt-3 grid gap-3 sm:grid-cols-3">
                        <div>
                          <div className="flex justify-between font-mono text-[10px] text-slateMuted">
                            <span>Survival Rate</span>
                            <span className="text-ivory">{(row.survival_rate * 100).toFixed(1)}%</span>
                          </div>
                          <div className="mt-1 h-2 bg-midnight">
                            <div
                              className="h-full bg-survived"
                              style={{ width: `${row.survival_rate * 100}%` }}
                            />
                          </div>
                        </div>
                        <div>
                          <div className="flex justify-between font-mono text-[10px] text-slateMuted">
                            <span>Solo Adult Men</span>
                            <span className="text-perishedDark">{(row.solo_male_pct * 100).toFixed(1)}%</span>
                          </div>
                          <div className="mt-1 h-2 bg-midnight">
                            <div
                              className="h-full bg-perished"
                              style={{ width: `${row.solo_male_pct * 100}%` }}
                            />
                          </div>
                        </div>
                        <div>
                          <div className="flex justify-between font-mono text-[10px] text-slateMuted">
                            <span>Shared Tickets</span>
                            <span className="text-champagne">{(row.shared_ticket_pct * 100).toFixed(1)}%</span>
                          </div>
                          <div className="mt-1 h-2 bg-midnight">
                            <div
                              className="h-full bg-gold"
                              style={{ width: `${row.shared_ticket_pct * 100}%` }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <ClaimVerificationBadge spec={fare_paradox.claim_verification} theme="dark" chapterCode="07" />
          </ScrollReveal>
        </div>
      </section>

      {/* CHAPTER 08 · THE HIDDEN STRUCTURE (SIMPSON'S PARADOX & MULTIVARIATE STRUCTURE) */}
      <section
        id="chapter-08"
        aria-labelledby="ch08-heading"
        className="border-b border-atlantic/15 bg-ivory py-20 text-midnight sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/40 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
                Chapter 08 · The Hidden Structure
              </p>
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Confounding switcher">
                {[
                  { id: "marginal", label: "Unadjusted Port Mix" },
                  { id: "stratified", label: "Stratified & CMH View" },
                  { id: "omnibus", label: "Omnibus V + VIF" },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    aria-pressed={simpsonView === tab.id}
                    onClick={() => setSimpsonView(tab.id as "marginal" | "stratified" | "omnibus")}
                    className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                      simpsonView === tab.id
                        ? "border-midnight bg-midnight text-champagne"
                        : "border-atlantic/25 bg-paper text-atlantic hover:border-gold"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-10 max-w-3xl">
              <h2
                id="ch08-heading"
                className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
              >
                Why Embarkation Port Masquerades as Geography — Until Class Stratifies the Table.
              </h2>
              <p className="mt-4 text-base leading-relaxed text-midnight/85">
                Across{" "}
                <strong className="font-mono">
                  n={hidden_structure.embarked_observed_n ?? 889}
                </strong>{" "}
                non-missing Embarked rows (excluding{" "}
                <span className="font-mono">{hidden_structure.embarked_missing_n ?? 2}</span> Missing
                who survived), Cherbourg recorded{" "}
                <strong className="font-mono">55.4%</strong> survival (93/168) versus{" "}
                <strong className="font-mono">33.7%</strong> (217/644) at Southampton (raw OR = 2.44). Yet
                boarding ports differed radically in cabin wealth: half of Cherbourg travelers held
                1st-class berths compared with fewer than one in five at Southampton. Stratifying
                within <code className="font-mono text-xs">Pclass</code> (and{" "}
                <code className="font-mono text-xs">Pclass &times; Sex</code>) on matching{" "}
                <span className="font-mono">n={hidden_structure.cmh_cs_n ?? 812}</span> C-vs-S rows reveals
                where marginal averages mislead.
              </p>
            </div>

            {simpsonView === "marginal" && (
              <div className="mt-8 grid gap-6 md:grid-cols-3">
                {hidden_structure.embarked_pclass_mix.map((port) => (
                  <div key={port.embarked} className="border border-atlantic/20 bg-paper p-6">
                    <p className="font-serif text-2xl text-midnight">
                      {portLabels[port.embarked] ?? port.embarked}
                    </p>
                    <p className="mt-1 font-mono text-[11px] uppercase tracking-wider text-ocean">
                      Passenger Class Share at Boarding
                    </p>
                    <div className="mt-4 flex h-6 w-full overflow-hidden border border-atlantic/20">
                      <div
                        style={{ width: `${port.pclass1_pct}%` }}
                        className="bg-survived"
                        title={`1st Class ${port.pclass1_pct}%`}
                      />
                      <div
                        style={{ width: `${port.pclass2_pct}%` }}
                        className="bg-gold"
                        title={`2nd Class ${port.pclass2_pct}%`}
                      />
                      <div
                        style={{ width: `${port.pclass3_pct}%` }}
                        className="bg-perished"
                        title={`3rd Class ${port.pclass3_pct}%`}
                      />
                    </div>
                    <dl className="mt-4 space-y-1.5 font-mono text-xs">
                      <div className="flex justify-between">
                        <dt className="text-atlantic/80">1st Class Share</dt>
                        <dd className="font-semibold text-midnight">{port.pclass1_pct}%</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-atlantic/80">2nd Class Share</dt>
                        <dd className="font-semibold text-midnight">{port.pclass2_pct}%</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-atlantic/80">3rd Class Share</dt>
                        <dd className="font-semibold text-midnight">{port.pclass3_pct}%</dd>
                      </div>
                    </dl>
                  </div>
                ))}
              </div>
            )}

            {simpsonView === "stratified" && (
              <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-start">
                <div className="min-w-0 border border-atlantic/20 bg-paper p-6 lg:col-span-8">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    Port Survival Stratified Inside Each Passenger Class · 95% Wilson CIs
                  </p>
                  <div className="mt-4 grid gap-3 sm:grid-cols-3">
                    {[1, 2, 3].map((pcls) => (
                      <div key={pcls} className="border border-atlantic/15 bg-ivory p-4">
                        <p className="border-b border-atlantic/15 pb-2 font-serif text-lg text-midnight">
                          Class {pcls}
                        </p>
                        <div className="mt-3 space-y-3">
                          {hidden_structure.embarked_stratified
                            .filter((r) => r.pclass === pcls)
                            .map((cell) => (
                              <div key={`${cell.embarked}-${cell.pclass}`} className="text-xs">
                                <div className="flex justify-between font-mono">
                                  <span>
                                    Port {cell.embarked} (n={cell.n})
                                  </span>
                                  <strong className="text-ocean">
                                    {(cell.survival_rate * 100).toFixed(1)}%
                                  </strong>
                                </div>
                                <div className="mt-1 h-2 w-full bg-paper">
                                  <div
                                    className="h-full bg-ocean"
                                    style={{ width: `${cell.survival_rate * 100}%` }}
                                  />
                                </div>
                                <p className="mt-0.5 font-mono text-[10px] text-atlantic/70">
                                  Wilson [{(cell.wilson_low * 100).toFixed(1)}%,{" "}
                                  {(cell.wilson_high * 100).toFixed(1)}%]
                                </p>
                              </div>
                            ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="min-w-0 border border-gold/50 bg-paper p-6 lg:col-span-4">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    CMH C vs. S Stratification (n={hidden_structure.cmh_cs_n ?? 812})
                  </p>
                  <p className="mt-3 font-serif text-4xl text-midnight">
                    OR = {hidden_structure.cmh_C_vs_S.pooled_or.toFixed(3)}
                  </p>
                  <p className="mt-1 font-mono text-xs text-atlantic/80">
                    Pclass-stratified 95% CI [{hidden_structure.cmh_C_vs_S.or_ci95[0].toFixed(3)},{" "}
                    {hidden_structure.cmh_C_vs_S.or_ci95[1].toFixed(3)}] (p ={" "}
                    {hidden_structure.cmh_C_vs_S.cmh_p.toFixed(4)})
                  </p>
                  {hidden_structure.cmh_C_vs_S_pclass_sex && (
                    <p className="mt-2 border-l-2 border-ocean/40 pl-2.5 font-mono text-xs text-ocean">
                      6-Stratum Pclass&times;Sex CMH OR ={" "}
                      <strong>{hidden_structure.cmh_C_vs_S_pclass_sex.pooled_or.toFixed(3)}</strong>{" "}
                      [{hidden_structure.cmh_C_vs_S_pclass_sex.or_ci95[0].toFixed(3)},{" "}
                      {hidden_structure.cmh_C_vs_S_pclass_sex.or_ci95[1].toFixed(3)}] (p ={" "}
                      {hidden_structure.cmh_C_vs_S_pclass_sex.cmh_p.toFixed(4)})
                    </p>
                  )}
                  <p className="mt-4 border-t border-atlantic/15 pt-3 text-xs leading-relaxed text-midnight/85">
                    Inside 1st Class, Cherbourg vs. Southampton drops to statistical noise (69.4% vs
                    58.3%, Fisher q=0.112). Even after jointly controlling for Pclass &times; Sex, a smaller
                    differential remains inside 3rd Class (female C 65.2% vs S 37.5%; male C 23.3% vs S 12.8%)—still
                    insufficient to isolate dock geography from passenger origin.
                  </p>
                </div>
              </div>
            )}

            {simpsonView === "omnibus" && (
              <div className="mt-8 grid gap-8 lg:grid-cols-12">
                <div className="min-w-0 border border-atlantic/20 bg-paper p-6 lg:col-span-7">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    Bias-Corrected Cramér&apos;s V Ranking (Benjamini-Hochberg FDR)
                  </p>
                  <div className="mt-4 space-y-2.5">
                    {hidden_structure.omnibus_effects.map((eff) => (
                      <div key={eff.variable} className="text-xs">
                        <div className="flex justify-between font-mono">
                          <span className="font-semibold text-midnight">{eff.variable}</span>
                          <span className="text-ocean">
                            V = {eff.cramers_v.toFixed(3)} · q = {eff.bh_fdr_q.toExponential(2)}
                          </span>
                        </div>
                        <div className="mt-1 h-2.5 w-full bg-ivory">
                          <div
                            className={`h-full ${eff.significant ? "bg-survived" : "bg-neutralData"}`}
                            style={{ width: `${Math.min(100, eff.cramers_v * 155)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="min-w-0 border border-atlantic/20 bg-paper p-6 lg:col-span-5">
                  <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                    Variance Inflation Factor (VIF) Singularities
                  </p>
                  <div className="mt-4 divide-y divide-atlantic/15 font-mono text-xs">
                    {hidden_structure.vif_table.map((row) => (
                      <div key={row.feature} className="flex items-center justify-between py-2">
                        <span className="text-midnight">{row.feature}</span>
                        <span
                          className={`font-semibold ${
                            row.vif === null ? "text-perishedInk" : "text-atlantic"
                          }`}
                        >
                          {row.vif === null ? "∞ (Exact Collinearity)" : row.vif.toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                  <p className="mt-4 border-l-2 border-perished pl-3 text-xs leading-relaxed text-midnight/85">
                    Because <code className="font-mono">FamilySize = SibSp + Parch + 1</code>, linear
                    models feeding all three simultaneously suffer exact matrix singularity (VIF =
                    &infin;). Drop one redundant term or use regularized/tree splits.
                  </p>
                </div>
              </div>
            )}

            <ClaimVerificationBadge
              spec={hidden_structure.claim_verification}
              theme="light"
              chapterCode="08"
            />
          </ScrollReveal>
        </div>
      </section>

      {/* CHAPTER 09 · THE MISSING EVIDENCE */}
      <section
        id="chapter-09"
        aria-labelledby="ch09-heading"
        className="border-b border-gold/30 bg-midnight py-20 text-ivory sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/25 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
                Chapter 09 · The Missing Evidence
              </p>
              <div className="flex gap-1.5" role="group" aria-label="Select missingness variable">
                {(["Age", "Cabin"] as const).map((v) => (
                  <button
                    key={v}
                    type="button"
                    aria-pressed={missingVar === v}
                    onClick={() => setMissingVar(v)}
                    className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                      missingVar === v
                        ? "border-gold bg-gold text-midnight"
                        : "border-ivory/25 bg-atlantic text-ivory hover:border-gold"
                    }`}
                  >
                    Inspect {v} Missingness
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-10 grid gap-10 lg:grid-cols-12 lg:items-start">
              <div className="min-w-0 lg:col-span-6">
                <h2
                  id="ch09-heading"
                  className="font-serif text-4xl font-medium leading-[1.1] text-ivory sm:text-5xl"
                >
                  Silences in the Manifest Speak Differently for Age Than for Cabin.
                </h2>
                <p className="mt-5 text-base leading-relaxed text-ivory/85">
                  Testing whether missingness still predicts survival inside{" "}
                  <code className="font-mono text-xs text-champagne">Pclass &times; Sex</code> strata separates
                  demographic composition from reporting selection—with one strict caveat:{" "}
                  <strong>non-rejection never proves MAR</strong>. In Class 1, Age missingness shows an
                  unadjusted -18.9 pp gap (p=0.0654) alongside a 70.0% male skew vs. 54.3% observed; once
                  both Pclass and Sex are controlled,{" "}
                  <strong className="text-champagne">
                    AgeMissing CMH OR = {missing_evidence.cmh_age_pclass_sex?.pooled_or ?? "0.931"} (p ={" "}
                    {missing_evidence.cmh_age_pclass_sex?.cmh_p.toFixed(3) ?? "0.753"})
                  </strong>{" "}
                  is compatible with conditional MAR under low cell power (P2 n=11 missing), whereas{" "}
                  <strong className="text-perishedDark">
                    CabinMissing CMH OR = {missing_evidence.cmh_cabin_pclass_sex?.pooled_or ?? "0.398"} (p ={" "}
                    {missing_evidence.cmh_cabin_pclass_sex?.cmh_p.toFixed(4) ?? "0.0039"})
                  </strong>{" "}
                  retains strong survivor-reporting selection.
                </p>

                {/* Train vs Test missingness drift */}
                <div className="mt-6 border border-gold/25 bg-atlantic/70 p-5">
                  <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-gold">
                    Competition Split Covariate Drift Audit (Train 891 vs. Test {missing_evidence.test_omissions.n_test})
                  </p>
                  <div className="mt-3 divide-y divide-gold/15 font-mono text-xs">
                    {missing_evidence.train_test_drift.map((row) => (
                      <div key={row.column} className="flex flex-wrap items-center justify-between gap-2 py-2">
                        <span className="text-ivory">{row.column}</span>
                        <span className="text-slateMuted">
                          Train {row.train_pct.toFixed(1)}% ({row.train_missing}) vs. Test{" "}
                          {row.test_pct.toFixed(1)}% ({row.test_missing}) · p = {row.fisher_p.toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Stratified Missing vs Observed comparison cards */}
              <div className="min-w-0 space-y-4 lg:col-span-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-gold">
                  {missingVar} Missing vs. Observed Survival Within Each Class
                </p>
                {filteredMissing.map((row) => (
                  <div key={`${row.variable}-${row.pclass}`} className="border border-gold/30 bg-atlantic/80 p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-serif text-xl text-ivory">
                        {row.variable} · Class {row.pclass}
                      </span>
                      <span
                        className={`border px-2 py-0.5 font-mono text-[10px] uppercase ${
                          row.fisher_p < 0.05
                            ? "border-perished/70 bg-perished/15 text-perishedDark"
                            : "border-gold/40 bg-midnight text-slateMuted"
                        }`}
                      >
                        Fisher p = {row.fisher_p.toFixed(4)} {row.fisher_p < 0.05 ? "(Significant)" : "(NS)"}
                      </span>
                    </div>
                    <div className="mt-3 grid grid-cols-2 gap-4 font-mono text-xs">
                      <div className="border border-ivory/10 bg-midnight/60 p-3">
                        <span className="block text-[10px] uppercase text-slateMuted">
                          Missing (n={row.n_missing} · {row.miss_pct_in_class.toFixed(1)}%)
                        </span>
                        <strong className="mt-1 block text-lg text-champagne">
                          {(row.surv_when_missing * 100).toFixed(1)}%
                        </strong>
                        <span className="block text-[10px] text-slateMuted">
                          CI [{(row.ci_missing[0] * 100).toFixed(1)}%, {(row.ci_missing[1] * 100).toFixed(1)}%]
                        </span>
                        {typeof row.male_pct_missing === "number" && (
                          <span className="mt-0.5 block text-[10px] text-slateMuted">
                            {row.male_pct_missing.toFixed(1)}% male
                          </span>
                        )}
                      </div>
                      <div className="border border-ivory/10 bg-midnight/60 p-3">
                        <span className="block text-[10px] uppercase text-slateMuted">
                          Observed (n={row.n_observed})
                        </span>
                        <strong className="mt-1 block text-lg text-survived">
                          {(row.surv_when_observed * 100).toFixed(1)}%
                        </strong>
                        <span className="block text-[10px] text-slateMuted">
                          CI [{((row.ci_observed[0] ?? 0) * 100).toFixed(1)}%,{" "}
                          {((row.ci_observed[1] ?? 0) * 100).toFixed(1)}%]
                        </span>
                        {typeof row.male_pct_observed === "number" && (
                          <span className="mt-0.5 block text-[10px] text-slateMuted">
                            {row.male_pct_observed.toFixed(1)}% male
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <ClaimVerificationBadge
              spec={missing_evidence.claim_verification}
              theme="dark"
              chapterCode="09"
            />
          </ScrollReveal>
        </div>
      </section>
    </>
  );
}
