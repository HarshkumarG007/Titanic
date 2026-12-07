"use client";

import React, { useEffect, useRef } from "react";
import type { EvidenceItem } from "@/lib/types";

interface EvidenceDrawerProps {
  item: EvidenceItem | null;
  onClose: () => void;
}

export function EvidenceDrawer({ item, onClose }: EvidenceDrawerProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!item) return;
    const previousFocus = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === "Tab" && panelRef.current) {
        const focusable = panelRef.current.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), textarea, input, select, [tabindex]:not([tabindex="-1"])',
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      previousFocus?.focus?.();
    };
  }, [item, onClose]);

  if (!item) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-midnight/75 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="evidence-drawer-title"
      onClick={onClose}
    >
      <div
        ref={panelRef}
        className="relative h-full w-full max-w-xl overflow-y-auto border-l border-gold/40 bg-ivory text-midnight shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="sticky top-0 z-10 flex items-start justify-between gap-4 border-b border-gold/30 bg-midnight px-6 py-5 text-ivory">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-gold">
              Methodology &amp; Evidence Inspector
            </p>
            <h2 id="evidence-drawer-title" className="mt-1 font-serif text-2xl text-ivory">
              {item.title}
            </h2>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close evidence drawer"
            className="border border-gold/40 px-3 py-1 font-mono text-xs uppercase tracking-widest text-champagne transition-colors hover:border-gold hover:bg-atlantic"
          >
            Close [Esc]
          </button>
        </div>

        <div className="space-y-6 p-6 sm:p-8">
          <div className="border-l-2 border-gold bg-paper/70 px-4 py-3">
            <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-ocean">
              Observed Result
            </p>
            <p className="mt-1.5 font-mono text-sm leading-relaxed text-midnight">
              {item.metric_summary}
            </p>
          </div>

          <dl className="space-y-5 text-sm leading-relaxed">
            <div className="border-b border-atlantic/15 pb-4">
              <dt className="font-mono text-[11px] uppercase tracking-[0.18em] text-atlantic/75">
                Denominator &amp; Sample Size
              </dt>
              <dd className="mt-1.5 text-midnight">
                {item.denominator}{" "}
                <span className="ml-1 inline-block border border-atlantic/20 bg-paper px-2 py-0.5 font-mono text-xs text-atlantic">
                  n = {item.sample_size}
                </span>
              </dd>
            </div>

            <div className="border-b border-atlantic/15 pb-4">
              <dt className="font-mono text-[11px] uppercase tracking-[0.18em] text-atlantic/75">
                Statistical Method &amp; Formula
              </dt>
              <dd className="mt-1.5 font-mono text-xs text-ocean sm:text-sm">{item.formula}</dd>
            </div>

            <div className="border-b border-atlantic/15 pb-4">
              <dt className="font-mono text-[11px] uppercase tracking-[0.18em] text-atlantic/75">
                Methodological Assumptions &amp; Interval Scale
              </dt>
              <dd className="mt-1.5 text-midnight/90">
                {item.assumptions}
                <span className="mt-2 block border-l-2 border-atlantic/25 pl-3 text-xs text-atlantic/80">
                  Single-cohort error bars plot 95% Wilson binomial score intervals; between-group
                  comparisons report a separate two-sample 95% Wald difference CI and log Odds Ratio
                  CI alongside the two-sided Fisher exact p-value.
                </span>
              </dd>
            </div>

            <div>
              <dt className="font-mono text-[11px] uppercase tracking-[0.18em] text-perishedInk">
                Limitations &amp; Non-Causal Caution
              </dt>
              <dd className="mt-1.5 text-midnight/90">{item.limitations}</dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
}
