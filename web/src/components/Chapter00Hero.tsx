"use client";

import React from "react";
import type { DatasetScope, ImageProvenanceItem } from "@/lib/types";

interface Chapter00HeroProps {
  scope: DatasetScope;
  heroImage: ImageProvenanceItem;
  onOpenEvidence: (key: string) => void;
}

export function Chapter00Hero({ scope, heroImage, onOpenEvidence }: Chapter00HeroProps) {
  return (
    <section
      id="chapter-00"
      aria-labelledby="hero-title"
      className="relative flex min-h-[calc(100vh-58px)] flex-col justify-between overflow-hidden border-b border-gold/30 bg-midnight text-ivory"
    >
      {/* Atmospheric historical backdrop (public-domain 1912 photograph) */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={heroImage.local_path}
          alt=""
          width={heroImage.width_px}
          height={heroImage.height_px}
          fetchPriority="high"
          decoding="async"
          className="h-full w-full object-cover object-center opacity-25 grayscale contrast-125"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-midnight/85 via-midnight/70 to-midnight" />
        <div className="absolute inset-0 bg-gradient-to-r from-midnight via-midnight/65 to-transparent" />
        <div className="archival-grid absolute inset-0 opacity-60" />
      </div>

      {/* Top coordinate & archival issue stripe */}
      <div className="relative z-10 mx-auto flex w-full max-w-6xl flex-wrap items-center justify-between gap-2 px-5 pt-6 sm:px-8 sm:pt-10">
        <p className="hero-stagger-1 font-mono text-[11px] uppercase tracking-[0.2em] text-gold sm:tracking-[0.24em]">
          The Atlantic · 01 · Titanic: Beyond the Numbers
        </p>
        <p className="hero-stagger-1 font-mono text-[11px] tracking-[0.12em] text-slateMuted">
          April 1912 · Competition Split ({scope.train_labeled_n} Train / {scope.test_unlabeled_n} Test)
        </p>
      </div>

      {/* Main monumental typography & invitation */}
      <div className="relative z-10 mx-auto my-auto w-full max-w-6xl px-5 py-8 sm:px-8 sm:py-12">
        <div className="max-w-3xl">
          <div className="hero-stagger-1 mb-6 h-px w-20 bg-gold" aria-hidden="true" />
          <h1
            id="hero-title"
            className="hero-stagger-2 font-serif text-5xl font-medium leading-[1.04] tracking-tight text-ivory sm:text-6xl lg:text-7xl"
          >
            The Sea Remembers.
            <span className="mt-1 block italic text-champagne">The Data Reveals.</span>
          </h1>
          <p className="hero-stagger-3 mt-7 max-w-2xl text-base leading-relaxed text-ivory/85 sm:text-lg">
            More than a century after the maiden voyage of RMS{" "}
            <em className="font-serif italic">Titanic</em>, surviving passenger competition records let us
            trace an evidence-driven question across twelve chapters: which demographic divides,
            life-stage thresholds, ticket networks, and missing-data biases govern the recorded
            numbers—and where must statistical proof stop short of historical guesswork?
          </p>

          <div className="hero-stagger-3 mt-10 flex flex-wrap items-center gap-4">
            <a
              href="#chapter-01"
              className="inline-flex items-center gap-3 border border-gold bg-gold/15 px-6 py-3.5 font-mono text-xs uppercase tracking-[0.18em] text-champagne transition-all duration-300 ease-editorial hover:bg-gold hover:text-midnight"
            >
              <span>Begin the Investigation</span>
              <span aria-hidden="true">↓</span>
            </a>
            <button
              type="button"
              onClick={() => onOpenEvidence("overall_outcome")}
              className="inline-flex items-center gap-2 border border-ivory/25 bg-atlantic/60 px-5 py-3.5 font-mono text-xs uppercase tracking-[0.15em] text-ivory/90 transition-colors hover:border-gold/70 hover:text-champagne"
            >
              Inspect Dataset Scope
            </button>
          </div>
        </div>
      </div>

      {/* Bottom factual boundary strip */}
      <div className="relative z-10 border-t border-gold/20 bg-midnight/85">
        <div className="mx-auto flex w-full max-w-6xl flex-col justify-between gap-4 px-5 py-5 sm:flex-row sm:items-center sm:px-8">
          <div className="flex flex-wrap items-center gap-x-8 gap-y-2 font-mono text-xs">
            <span>
              <strong className="text-champagne">{scope.train_labeled_n}</strong>{" "}
              <span className="text-slateMuted">Labeled Training Records</span>
            </span>
            <span>
              <strong className="text-neutralData">{scope.test_unlabeled_n}</strong>{" "}
              <span className="text-slateMuted">Unlabeled Test Records</span>
            </span>
            <span>
              <strong className="text-survived">
                {(scope.overall_survival_rate * 100).toFixed(2)}%
              </strong>{" "}
              <span className="text-slateMuted">
                Observed Sample Survival (95% CI{" "}
                {(scope.overall_wilson_95_ci[0] * 100).toFixed(1)}%–
                {(scope.overall_wilson_95_ci[1] * 100).toFixed(1)}%)
              </span>
            </span>
          </div>
          <div className="flex flex-col items-start gap-1 text-left sm:items-end sm:text-right">
            <p className="font-mono text-[10px] tracking-wide text-slateMuted">
              Archival Plate: {heroImage.author}, {heroImage.date} · {heroImage.license}
            </p>
            <p className="font-mono text-[10px] tracking-wide text-slateMuted">
              Dataset:{" "}
              <a
                href="https://www.kaggle.com/competitions/titanic"
                target="_blank"
                rel="noopener noreferrer"
                className="text-champagne underline decoration-gold/40 hover:text-gold"
              >
                Kaggle Titanic (Will Cukierski, 2012)
              </a>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
