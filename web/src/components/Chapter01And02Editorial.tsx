"use client";

import React, { useState } from "react";
import type { AtlanticArchivePayload, ImageProvenanceItem } from "@/lib/types";
import { PopulationExplorer } from "./PopulationExplorer";
import { ScrollReveal } from "./ScrollReveal";

interface Chapter01And02EditorialProps {
  data: AtlanticArchivePayload;
  dockImage: ImageProvenanceItem;
  onOpenEvidence: (key: string) => void;
}

export function Chapter01And02Editorial({
  data,
  dockImage,
  onOpenEvidence,
}: Chapter01And02EditorialProps) {
  const [spotlightActive, setSpotlightActive] = useState(false);
  const [spotlightPos, setSpotlightPos] = useState({ x: 50, y: 50 });
  const [annotationOpen, setAnnotationOpen] = useState(false);

  const { dataset_scope: scope, chapter01_population: pop } = data;
  const totalCompetitionSplit = scope.train_labeled_n + scope.test_unlabeled_n;

  return (
    <>
      {/* CHAPTER 01 — WARM IVORY EDITORIAL SECTION */}
      <section
        id="chapter-01"
        aria-labelledby="ch01-heading"
        className="border-b border-atlantic/15 bg-ivory py-20 text-midnight sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/40 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
                Chapter 01 · The Manifest
              </p>
              <button
                type="button"
                onClick={() => onOpenEvidence("population_missingness")}
                className="border border-atlantic/25 bg-paper px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] text-atlantic transition-colors hover:border-gold hover:bg-champagne/40"
              >
                Show Missingness Evidence
              </button>
            </div>
          </ScrollReveal>

          <div className="mt-10 grid gap-12 lg:grid-cols-12 lg:items-start">
            {/* Editorial Narrative Column (40% story density, generous measure) */}
            <div className="min-w-0 lg:col-span-6">
              <ScrollReveal>
                <h2
                  id="ch01-heading"
                  className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
                >
                  Before the Voyage, a Stratified Population.
                </h2>
                <div className="mt-6 space-y-5 text-base leading-relaxed text-midnight/85 sm:text-[17px]">
                  <p>
                    Before examining who lived and who died, we inspect who enters the recorded
                    evidence. In this competition dataset, survival labels exist exclusively for{" "}
                    <strong className="font-semibold text-midnight">
                      {scope.train_labeled_n} training records
                    </strong>
                    , while{" "}
                    <strong className="font-semibold text-midnight">
                      {scope.test_unlabeled_n} test records
                    </strong>{" "}
                    remain strictly unlabeled. Together they form the benchmark split—not an
                    exhaustive historical roster of the ship&apos;s estimated ~2,224 passengers and
                    crew.
                  </p>
                  <p>
                    Even inside these {scope.train_labeled_n} observations, the passenger population
                    was heavily skewed before the voyage began: 3rd-class passengers form the
                    clear majority ({pop.pclass[2].n} rows, {pop.pclass[2].share_pct}%), men
                    outnumber women nearly two to one ({pop.sex[1].n} vs. {pop.sex[0].n}), and
                    passenger age omits nearly one in five records ({pop.age_stats.missing_n} missing,{" "}
                    {pop.age_stats.missing_pct}%)—concentrated disproportionately in 3rd Class (
                    {pop.age_stats.missing_in_class3_n} of {pop.age_stats.missing_n} omissions).
                  </p>
                </div>

                {/* Key summary stat ledger */}
                <div className="mt-8 grid grid-cols-2 gap-4 border-t border-atlantic/15 pt-6 sm:grid-cols-3">
                  <div>
                    <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-atlantic/75">
                      Median Age (Observed)
                    </p>
                    <p className="mt-1 font-serif text-3xl text-midnight">
                      {pop.age_stats.median} yr
                    </p>
                    <p className="font-mono text-[11px] text-atlantic/70">
                      n = {pop.age_stats.observed_n} ({pop.age_stats.missing_n} missing)
                    </p>
                  </div>
                  <div>
                    <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-atlantic/75">
                      Median Per-Person Fare
                    </p>
                    <p className="mt-1 font-serif text-3xl text-midnight">
                      £{pop.fare_stats.median_fare_per_person}
                    </p>
                    <p className="font-mono text-[11px] text-atlantic/70">
                      Ticket median £{pop.fare_stats.median_ticket_fare}
                    </p>
                  </div>
                  <div className="col-span-2 sm:col-span-1">
                    <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-atlantic/75">
                      Zero-Fare Records
                    </p>
                    <p className="mt-1 font-serif text-3xl text-midnight">
                      {pop.fare_stats.zero_fare_n} rows
                    </p>
                    <p className="font-mono text-[11px] text-atlantic/70">
                      Complimentary / crew tickets
                    </p>
                  </div>
                </div>
              </ScrollReveal>
            </div>

            {/* Reference B: Interactive Discovery Archival Plate */}
            <div className="min-w-0 lg:col-span-6">
              <ScrollReveal>
                <figure className="border border-gold/45 bg-paper p-3 shadow-sm">
                  <div
                    className="relative aspect-[16/10] w-full overflow-hidden bg-midnight"
                    onMouseEnter={() => setSpotlightActive(true)}
                    onMouseLeave={() => setSpotlightActive(false)}
                    onMouseMove={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const x = ((e.clientX - rect.left) / rect.width) * 100;
                      const y = ((e.clientY - rect.top) / rect.height) * 100;
                      setSpotlightPos({ x, y });
                    }}
                  >
                    {/* Base archival plate */}
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={dockImage.local_path}
                      alt={dockImage.alt}
                      width={dockImage.width_px}
                      height={dockImage.height_px}
                      loading="lazy"
                      decoding="async"
                      className="h-full w-full object-cover opacity-80 sepia-[0.22]"
                    />

                    {/* Subtle spotlight detail layer (Ref B pattern) */}
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 transition-opacity duration-300"
                      style={{
                        opacity: spotlightActive || annotationOpen ? 1 : 0,
                        WebkitMaskImage: annotationOpen
                          ? "none"
                          : `radial-gradient(circle 130px at ${spotlightPos.x}% ${spotlightPos.y}%, black 0%, transparent 100%)`,
                        maskImage: annotationOpen
                          ? "none"
                          : `radial-gradient(circle 130px at ${spotlightPos.x}% ${spotlightPos.y}%, black 0%, transparent 100%)`,
                      }}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={dockImage.local_path}
                        alt=""
                        width={dockImage.width_px}
                        height={dockImage.height_px}
                        loading="lazy"
                        decoding="async"
                        className="h-full w-full scale-[1.03] object-cover brightness-110 contrast-125"
                      />
                    </div>

                    {/* Archival overlay caption toggleable on touch & keyboard */}
                    {annotationOpen && (
                      <div className="absolute inset-x-3 bottom-3 border border-gold/60 bg-midnight/90 p-3.5 text-xs leading-relaxed text-ivory">
                        <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-gold">
                          Archival Context · Southampton Dock (10 April 1912)
                        </p>
                        <p className="mt-1 text-ivory/90">
                          Southampton accounted for <strong>644 of 891</strong> labeled training
                          records (72.3%) and <strong>270 of 418</strong> unlabeled test records—spanning
                          crew-complement crossings, emigrant 3rd-class families, and 1st-class
                          saloon passengers.
                        </p>
                      </div>
                    )}
                  </div>

                  <figcaption className="mt-3 flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-atlantic/85">
                    <span>
                      <strong>Archival Plate:</strong> {dockImage.date} · {dockImage.license} (
                      <a
                        href={dockImage.commons_page}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="underline decoration-gold/60 hover:text-midnight"
                      >
                        Wikimedia Commons
                      </a>
                      )
                    </span>
                    <button
                      type="button"
                      aria-expanded={annotationOpen}
                      onClick={() => setAnnotationOpen((v) => !v)}
                      className="border border-atlantic/25 bg-ivory px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-midnight transition-colors hover:border-gold"
                    >
                      {annotationOpen ? "Hide Plate Context" : "Inspect Plate Context"}
                    </button>
                  </figcaption>
                </figure>
              </ScrollReveal>
            </div>
          </div>

          {/* Interactive Chapter 01 Distribution Explorer */}
          <div className="mt-14">
            <ScrollReveal>
              <PopulationExplorer population={pop} totalN={scope.train_labeled_n} />
            </ScrollReveal>
          </div>
        </div>
      </section>

      {/* CHAPTER 02 — DEEP ATLANTIC OUTCOMES REVEAL */}
      <section
        id="chapter-02"
        aria-labelledby="ch02-heading"
        className="border-b border-gold/30 bg-atlantic py-20 text-ivory sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/25 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
                Chapter 02 · The Outcome
              </p>
              <button
                type="button"
                onClick={() => onOpenEvidence("overall_outcome")}
                className="border border-gold/45 bg-midnight/60 px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-[0.14em] text-champagne transition-colors hover:border-gold hover:bg-ocean"
              >
                How Was This Calculated?
              </button>
            </div>

            <div className="mt-10 grid gap-10 lg:grid-cols-12 lg:items-center">
              <div className="lg:col-span-6">
                <h2
                  id="ch02-heading"
                  className="font-serif text-4xl font-medium leading-[1.1] text-ivory sm:text-5xl"
                >
                  342 Lives Recorded as Saved.
                </h2>
                <p className="mt-6 text-base leading-relaxed text-ivory/85 sm:text-[17px]">
                  Of the <strong className="text-ivory">{scope.train_labeled_n} passengers</strong>{" "}
                  whose outcomes are recorded in the training dataset,{" "}
                  <strong className="text-survived">{scope.survived_n} survived</strong> and{" "}
                  <strong className="text-perishedDark">{scope.perished_n} did not survive</strong>.
                  That observed survival proportion—
                  <strong className="font-mono text-champagne">
                    {(scope.overall_survival_rate * 100).toFixed(2)}%
                  </strong>{" "}
                  (95% Wilson CI: {(scope.overall_wilson_95_ci[0] * 100).toFixed(2)}%–
                  {(scope.overall_wilson_95_ci[1] * 100).toFixed(2)}%)—serves as our factual
                  baseline before testing any demographic comparisons.
                </p>
                <p className="mt-4 text-sm leading-relaxed text-slateMuted">
                  Crucially, the remaining{" "}
                  <strong className="text-ivory">{scope.test_unlabeled_n} observations</strong> in{" "}
                  <code className="font-mono text-xs text-champagne">test.csv</code> carry{" "}
                  <em>no survival labels</em> in this competition dataset. Every survival claim
                  throughout this archive rests strictly on the {scope.train_labeled_n} labeled
                  observations.
                </p>
              </div>

              {/* Monumental Statistical Callout & Sample-Scope Strip */}
              <div className="border border-gold/30 bg-midnight/75 p-6 sm:p-8 lg:col-span-6">
                <div className="grid grid-cols-3 gap-4 border-b border-gold/20 pb-6 text-center sm:text-left">
                  <div>
                    <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-survived">
                      Survived
                    </p>
                    <p className="mt-1 font-serif text-4xl text-ivory sm:text-5xl">
                      {scope.survived_n}
                    </p>
                    <p className="font-mono text-xs text-slateMuted">
                      {((scope.survived_n / scope.train_labeled_n) * 100).toFixed(2)}% of train
                    </p>
                  </div>
                  <div>
                    <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-perishedDark">
                      Perished
                    </p>
                    <p className="mt-1 font-serif text-4xl text-ivory sm:text-5xl">
                      {scope.perished_n}
                    </p>
                    <p className="font-mono text-xs text-slateMuted">
                      {((scope.perished_n / scope.train_labeled_n) * 100).toFixed(2)}% of train
                    </p>
                  </div>
                  <div>
                    <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-neutralData">
                      Unlabeled Test
                    </p>
                    <p className="mt-1 font-serif text-4xl text-neutralData sm:text-5xl">
                      {scope.test_unlabeled_n}
                    </p>
                    <p className="font-mono text-xs text-slateMuted">Outcomes hidden</p>
                  </div>
                </div>

                {/* Proportional Visual Bar separating Train Labeled vs Test Unlabeled */}
                <div className="mt-6">
                  <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-slateMuted">
                    <span>
                      Dataset Partition Overview ({scope.train_labeled_n} Labeled Train ·{" "}
                      {scope.test_unlabeled_n} Unlabeled Test)
                    </span>
                    <span>Total split = {totalCompetitionSplit}</span>
                  </div>
                  <div
                    className="flex h-6 w-full overflow-hidden border border-gold/25"
                    role="img"
                    aria-label={`Dataset partition: ${scope.survived_n} labeled survived, ${scope.perished_n} labeled perished, ${scope.test_unlabeled_n} unlabeled test`}
                  >
                    <div
                      style={{ width: `${(scope.survived_n / totalCompetitionSplit) * 100}%` }}
                      className="bg-survived"
                      title={`Survived (train): ${scope.survived_n}`}
                    />
                    <div
                      style={{ width: `${(scope.perished_n / totalCompetitionSplit) * 100}%` }}
                      className="bg-perished"
                      title={`Perished (train): ${scope.perished_n}`}
                    />
                    <div
                      style={{ width: `${(scope.test_unlabeled_n / totalCompetitionSplit) * 100}%` }}
                      className="bg-neutralData/55"
                      title={`Unlabeled Test: ${scope.test_unlabeled_n}`}
                    />
                  </div>
                  <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1 font-mono text-[11px] text-ivory/80">
                    <span className="inline-flex items-center gap-2">
                      <span className="inline-block h-2.5 w-2.5 bg-survived" />
                      Survived (Train, 342)
                    </span>
                    <span className="inline-flex items-center gap-2">
                      <span className="inline-block h-2.5 w-2.5 bg-perished" />
                      Perished (Train, 549)
                    </span>
                    <span className="inline-flex items-center gap-2">
                      <span className="inline-block h-2.5 w-2.5 bg-neutralData/55" />
                      Unlabeled Test Split (418 · Never Inferred)
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </ScrollReveal>
        </div>
      </section>
    </>
  );
}
