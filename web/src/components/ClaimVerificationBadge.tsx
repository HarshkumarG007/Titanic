"use client";

import React, { useState } from "react";
import type { ClaimVerification } from "@/lib/types";

interface ClaimVerificationBadgeProps {
  spec: ClaimVerification;
  theme?: "light" | "dark";
  chapterCode: string;
}

export function ClaimVerificationBadge({
  spec,
  theme = "light",
  chapterCode,
}: ClaimVerificationBadgeProps) {
  const [expanded, setExpanded] = useState(true);

  const verdictStyle = (() => {
    if (spec.verdict.includes("Confirmed")) {
      return theme === "dark"
        ? "border-survived/60 bg-survived/15 text-survived"
        : "border-survived/60 bg-survived/10 text-[#1F6A57]";
    }
    if (spec.verdict.includes("Refuted")) {
      return theme === "dark"
        ? "border-perished/60 bg-perished/15 text-perishedDark"
        : "border-perishedInk/60 bg-perished/10 text-perishedInk";
    }
    return theme === "dark"
      ? "border-gold/70 bg-gold/15 text-champagne"
      : "border-gold bg-gold/15 text-midnight";
  })();

  const wrapClass =
    theme === "dark"
      ? "border border-gold/30 bg-midnight/80 text-ivory"
      : "border border-atlantic/20 bg-ivory text-midnight";

  const mutedText = theme === "dark" ? "text-slateMuted" : "text-atlantic/75";
  const borderInner = theme === "dark" ? "border-gold/20" : "border-atlantic/15";

  return (
    <aside
      aria-label={`Chapter ${chapterCode} Claim Verification Audit`}
      className={`mt-10 ${wrapClass} p-5 sm:p-7`}
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`font-mono text-[10px] uppercase tracking-[0.2em] ${
                theme === "dark" ? "text-gold" : "text-ocean"
              }`}
            >
              Claim Verification · Ch {chapterCode}
            </span>
            <span
              className={`inline-block border px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-[0.14em] ${verdictStyle}`}
            >
              Verdict: {spec.verdict}
            </span>
          </div>
          <p className="mt-2.5 font-serif text-lg leading-snug sm:text-xl">{spec.claim}</p>
        </div>

        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
          className={`shrink-0 border px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.14em] transition-colors ${
            theme === "dark"
              ? "border-gold/40 bg-atlantic text-champagne hover:border-gold"
              : "border-atlantic/25 bg-paper text-atlantic hover:border-gold"
          }`}
        >
          {expanded ? "Hide Audit Ledger" : "Inspect Audit Ledger"}
        </button>
      </div>

      {expanded && (
        <dl className={`mt-5 grid gap-4 border-t pt-5 text-xs leading-relaxed sm:grid-cols-2 lg:grid-cols-3 ${borderInner}`}>
          <div>
            <dt className={`font-mono text-[10px] uppercase tracking-[0.16em] ${mutedText}`}>
              Denominator &amp; Sample
            </dt>
            <dd className="mt-1">{spec.denominator}</dd>
          </div>
          <div>
            <dt className={`font-mono text-[10px] uppercase tracking-[0.16em] ${mutedText}`}>
              Effect Size &amp; Magnitude
            </dt>
            <dd className="mt-1 font-mono">{spec.effect_size}</dd>
          </div>
          <div>
            <dt className={`font-mono text-[10px] uppercase tracking-[0.16em] ${mutedText}`}>
              Uncertainty Interval
            </dt>
            <dd className="mt-1 font-mono">{spec.uncertainty}</dd>
          </div>
          <div>
            <dt className={`font-mono text-[10px] uppercase tracking-[0.16em] ${mutedText}`}>
              Statistical Test &amp; Adjustment
            </dt>
            <dd className="mt-1 font-mono">{spec.statistical_test}</dd>
          </div>
          <div>
            <dt className={`font-mono text-[10px] uppercase tracking-[0.16em] ${mutedText}`}>
              Falsification Check
            </dt>
            <dd className="mt-1">{spec.falsification_attempt}</dd>
          </div>
          <div>
            <dt className={`font-mono text-[10px] uppercase tracking-[0.16em] ${mutedText}`}>
              Confounding &amp; Bias Note
            </dt>
            <dd className="mt-1">{spec.confounding_note}</dd>
          </div>
        </dl>
      )}

      <p
        className={`mt-4 border-l-2 border-gold pl-3.5 text-sm leading-relaxed ${
          theme === "dark" ? "text-champagne/95" : "text-midnight/90"
        }`}
      >
        <strong>Plain Reading:</strong> {spec.plain_interpretation}
      </p>
    </aside>
  );
}
