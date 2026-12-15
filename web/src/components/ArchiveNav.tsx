"use client";

import React, { useEffect, useRef, useState } from "react";

export interface EvidenceTriggerProps {
  onOpenEvidence: (key: string) => void;
}

const CHAPTER_LINKS = [
  { id: "chapter-00", code: "00", label: "Prologue · The Atlantic" },
  { id: "chapter-01", code: "01", label: "The Manifest" },
  { id: "chapter-02", code: "02", label: "The Outcome" },
  { id: "chapter-03", code: "03", label: "The Investigation" },
  { id: "chapter-04", code: "04", label: "The Human Divide" },
  { id: "chapter-05", code: "05", label: "The Age Paradox" },
  { id: "chapter-06", code: "06", label: "The Family Equation" },
  { id: "chapter-07", code: "07", label: "The Price of Survival" },
  { id: "chapter-08", code: "08", label: "The Hidden Structure" },
  { id: "chapter-09", code: "09", label: "The Missing Evidence" },
  { id: "chapter-10", code: "10", label: "The Passenger Archive" },
  { id: "chapter-11", code: "11", label: "The Evidence Room" },
  { id: "chapter-12", code: "12", label: "The Final Verdict" },
] as const;

export function ArchiveNav({ onOpenEvidence }: EvidenceTriggerProps) {
  const [scrollPct, setScrollPct] = useState(0);
  const [activeId, setActiveId] = useState<string>("chapter-00");
  const [indexOpen, setIndexOpen] = useState(false);
  const indexBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    const onScroll = () => {
      const doc = document.documentElement;
      const maxScroll = Math.max(1, doc.scrollHeight - window.innerHeight);
      const pct = Math.max(0, Math.min(100, (window.scrollY / maxScroll) * 100));
      setScrollPct(pct);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const elements = CHAPTER_LINKS.map((c) => document.getElementById(c.id)).filter(
      (el): el is HTMLElement => el !== null,
    );
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => Math.abs(a.boundingClientRect.top) - Math.abs(b.boundingClientRect.top));
        if (visible[0]?.target.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-22% 0px -58% 0px", threshold: [0.01, 0.25] },
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!indexOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setIndexOpen(false);
        indexBtnRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [indexOpen]);

  const activeChapter = CHAPTER_LINKS.find((c) => c.id === activeId) ?? CHAPTER_LINKS[0];

  return (
    <header className="sticky top-0 z-40 border-b border-gold/25 bg-midnight/95 backdrop-blur-md">
      {/* Subtle archival gold reading-progress rule */}
      <div aria-hidden="true" className="h-[2px] w-full bg-gold/15">
        <div
          className="h-full bg-gold transition-[width] duration-150 ease-out"
          style={{ width: `${scrollPct.toFixed(1)}%` }}
        />
      </div>

      <div className="mx-auto flex max-w-6xl items-center justify-between gap-2 px-3 py-2.5 sm:gap-4 sm:px-8 sm:py-3">
        <a
          href="#chapter-00"
          className="group flex min-w-0 shrink-0 items-center gap-2.5 text-left"
          aria-label="Return to top of The Atlantic Archive"
        >
          <span
            aria-hidden="true"
            className="hidden h-7 w-7 shrink-0 items-center justify-center border border-gold/50 font-serif text-xs text-champagne transition-colors group-hover:border-gold min-[400px]:inline-flex"
          >
            AA
          </span>
          <span className="flex min-w-0 flex-col">
            <span className="whitespace-nowrap font-serif text-[11px] tracking-[0.08em] text-ivory min-[420px]:text-xs sm:text-base sm:tracking-[0.14em]">
              <span className="hidden min-[430px]:inline">THE </span>ATLANTIC ARCHIVE
            </span>
            <span className="hidden font-mono text-[10px] uppercase tracking-[0.18em] text-gold sm:block">
              Ch {activeChapter.code} · {activeChapter.label}
            </span>
          </span>
        </a>

        <nav aria-label="Chapter Navigation" className="flex shrink-0 items-center gap-1.5 sm:gap-4">
          <a
            href="#chapter-01"
            className={`hidden whitespace-nowrap font-mono text-xs uppercase tracking-[0.13em] transition-colors lg:inline-block ${
              activeId === "chapter-01" || activeId === "chapter-02"
                ? "text-gold"
                : "text-champagne/80 hover:text-gold"
            }`}
          >
            01–02 Manifest
          </a>
          <a
            href="#chapter-03"
            className={`hidden whitespace-nowrap font-mono text-xs uppercase tracking-[0.13em] transition-colors md:inline-block ${
              activeId === "chapter-03" ? "text-gold" : "text-champagne/80 hover:text-gold"
            }`}
          >
            03 Lab
          </a>
          <a
            href="#chapter-04"
            className={`hidden whitespace-nowrap font-mono text-xs uppercase tracking-[0.13em] transition-colors lg:inline-block ${
              ["chapter-04", "chapter-05", "chapter-06", "chapter-07", "chapter-08", "chapter-09"].includes(activeId)
                ? "text-gold"
                : "text-champagne/80 hover:text-gold"
            }`}
          >
            04–09 Deep Dive
          </a>
          <a
            href="#chapter-10"
            className={`hidden whitespace-nowrap font-mono text-xs uppercase tracking-[0.13em] transition-colors lg:inline-block ${
              ["chapter-10", "chapter-11", "chapter-12"].includes(activeId)
                ? "text-gold"
                : "text-champagne/80 hover:text-gold"
            }`}
          >
            10–12 Verdict
          </a>

          <div className="relative">
            <button
              ref={indexBtnRef}
              type="button"
              aria-expanded={indexOpen}
              aria-controls={indexOpen ? "chapter-index-drawer" : undefined}
              onClick={() => setIndexOpen((prev) => !prev)}
              className="whitespace-nowrap border border-ivory/25 bg-midnight px-2 py-1.5 font-mono text-[10px] uppercase tracking-[0.08em] text-ivory/90 transition-colors hover:border-gold hover:text-champagne sm:px-2.5 sm:text-[11px]"
            >
              <span className="hidden min-[460px]:inline">Ch {activeChapter.code} · </span>Index
            </button>

            {indexOpen && (
              <div
                id="chapter-index-drawer"
                role="region"
                aria-label="All investigation chapters"
                className="absolute right-0 mt-2 w-72 border border-gold/45 bg-midnight p-3 shadow-2xl"
              >
                <div className="mb-2 flex items-center justify-between border-b border-gold/20 pb-1.5">
                  <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-gold">
                    Voyage Index (00–12)
                  </span>
                  <button
                    type="button"
                    onClick={() => setIndexOpen(false)}
                    className="font-mono text-[10px] uppercase text-slateMuted hover:text-ivory"
                  >
                    Close
                  </button>
                </div>
                <ul className="max-h-[65vh] space-y-1 overflow-y-auto">
                  {CHAPTER_LINKS.map((ch) => {
                    const isCurrent = ch.id === activeId;
                    return (
                      <li key={ch.id}>
                        <a
                          href={`#${ch.id}`}
                          onClick={() => setIndexOpen(false)}
                          className={`flex items-center justify-between px-2.5 py-1.5 font-mono text-[11px] transition-colors ${
                            isCurrent
                              ? "border-l-2 border-gold bg-atlantic text-champagne"
                              : "text-ivory/80 hover:bg-atlantic/60 hover:text-ivory"
                          }`}
                        >
                          <span>
                            <span className="mr-2 text-gold">{ch.code}</span>
                            {ch.label}
                          </span>
                          {isCurrent && <span className="text-[9px] uppercase text-gold">Now</span>}
                        </a>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => onOpenEvidence("overall_outcome")}
            className="whitespace-nowrap border border-gold/50 bg-atlantic/80 px-2 py-1.5 font-mono text-[10px] uppercase tracking-[0.08em] text-champagne transition-colors hover:border-gold hover:bg-ocean sm:px-3 sm:text-[11px] sm:tracking-[0.11em]"
          >
            Methodology
          </button>
        </nav>
      </div>
    </header>
  );
}
