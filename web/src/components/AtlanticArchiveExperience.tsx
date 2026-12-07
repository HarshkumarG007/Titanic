"use client";

import React, { useState } from "react";
import type { AtlanticArchivePayload, EvidenceItem, ImageProvenanceItem } from "@/lib/types";
import { ArchiveNav } from "./ArchiveNav";
import { Chapter00Hero } from "./Chapter00Hero";
import { Chapter01And02Editorial } from "./Chapter01And02Editorial";
import { Chapter03ComparisonLab } from "./Chapter03ComparisonLab";
import { Chapter04To06DeepDive } from "./Chapter04To06DeepDive";
import { Chapter07To09ParadoxAndLimits } from "./Chapter07To09ParadoxAndLimits";
import { Chapter10To12ArchiveAndVerdict } from "./Chapter10To12ArchiveAndVerdict";
import { EvidenceDrawer } from "./EvidenceDrawer";

interface AtlanticArchiveExperienceProps {
  data: AtlanticArchivePayload;
  provenance: ImageProvenanceItem[];
}

export function AtlanticArchiveExperience({
  data,
  provenance,
}: AtlanticArchiveExperienceProps) {
  const [activeEvidence, setActiveEvidence] = useState<EvidenceItem | null>(null);

  const heroImage = provenance[0];
  const dockImage = provenance[1] ?? provenance[0];

  const handleOpenEvidenceKey = (key: string) => {
    const found = data.evidence_registry[key];
    if (found) {
      setActiveEvidence(found);
    }
  };

  return (
    <div className="min-h-screen bg-midnight text-ivory">
      <ArchiveNav onOpenEvidence={handleOpenEvidenceKey} />

      <main>
        <Chapter00Hero
          scope={data.dataset_scope}
          heroImage={heroImage}
          onOpenEvidence={handleOpenEvidenceKey}
        />

        <Chapter01And02Editorial
          data={data}
          dockImage={dockImage}
          onOpenEvidence={handleOpenEvidenceKey}
        />

        <Chapter03ComparisonLab
          data={data}
          onInspectCustomEvidence={(item) => setActiveEvidence(item)}
        />

        <Chapter04To06DeepDive data={data} onOpenEvidence={handleOpenEvidenceKey} />

        <Chapter07To09ParadoxAndLimits data={data} />

        <Chapter10To12ArchiveAndVerdict data={data} />
      </main>

      <footer className="border-t border-gold/25 bg-midnight py-14 text-ivory">
        <div className="mx-auto grid max-w-6xl gap-8 px-5 sm:grid-cols-12 sm:px-8">
          <div className="sm:col-span-7">
            <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-gold">
              The Atlantic Archive · Complete Edition (Ch 00–12)
            </p>
            <h2 className="mt-2 font-serif text-2xl text-ivory">
              Scientific Integrity, Dataset Attribution &amp; License
            </h2>
            <p className="mt-3 max-w-2xl text-sm leading-relaxed text-ivory/80">
              {data.dataset_scope.historical_scope_note} Statistical calculations in this edition
              consume verified Python outputs from{" "}
              <code className="font-mono text-xs text-champagne">src/eda/</code> (schema v
              {data.schema_version}) paired with contract-tested two-sample Fisher exact and
              Wilson score routines.
            </p>

            <div className="mt-5 max-w-2xl border-l-2 border-gold/50 bg-atlantic/45 px-4 py-3.5 text-xs leading-relaxed text-ivory/85">
              <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-champagne">
                Original Dataset Shoutout &amp; Creator Credits
              </p>
              <p className="mt-1.5">
                Competition manifest records (<code className="font-mono text-[11px] text-champagne">train.csv</code>,{" "}
                <code className="font-mono text-[11px] text-champagne">test.csv</code>) originate from Kaggle&apos;s{" "}
                <a
                  href="https://www.kaggle.com/competitions/titanic"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-champagne underline decoration-gold/50 hover:text-gold"
                >
                  Titanic - Machine Learning from Disaster
                </a>{" "}
                (
                <a
                  href="https://www.kaggle.com/competitions/titanic/data"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-champagne underline decoration-gold/50 hover:text-gold"
                >
                  Direct Data Archive
                </a>
                ), created and published by <strong className="text-ivory">Will Cukierski</strong>{" "}
                (Kaggle, 2012).
              </p>
              <p className="mt-1.5 text-ivory/75">
                Adapted from the upstream <code className="font-mono text-[11px]">titanic3</code>{" "}
                statistical benchmark curated by <strong className="text-ivory/95">Thomas Cason</strong>{" "}
                (University of Virginia) and maintained by{" "}
                <strong className="text-ivory/95">Prof. Frank E. Harrell Jr.</strong> (
                <a
                  href="https://hbiostat.org/data/"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-champagne underline decoration-gold/40 hover:text-gold"
                >
                  Vanderbilt Biostatistics
                </a>
                , <code className="font-mono text-[11px]">Hmisc</code>), building upon{" "}
                <em>Encyclopedia Titanica</em> and Eaton &amp; Haas (1994).
              </p>
            </div>
          </div>

          <div className="sm:col-span-5 sm:border-l sm:border-gold/20 sm:pl-6">
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-champagne">
              Code License &amp; Data Terms
            </p>
            <p className="mt-2 text-xs leading-relaxed text-ivory/80">
              Original codebase, statistical compiler, and editorial interface licensed under the{" "}
              <a
                href="https://github.com/HarshkumarG007/Titanic/blob/main/LICENSE"
                target="_blank"
                rel="noopener noreferrer"
                className="text-champagne underline decoration-gold/50 hover:text-gold"
              >
                MIT License
              </a>{" "}
              (Copyright &copy; 2026 Harshkumar ·{" "}
              <a
                href="https://github.com/HarshkumarG007/Titanic"
                target="_blank"
                rel="noopener noreferrer"
                className="text-champagne underline decoration-gold/50 hover:text-gold"
              >
                HarshkumarG007/Titanic
              </a>
              ). Competition data remains governed by{" "}
              <a
                href="https://www.kaggle.com/terms"
                target="_blank"
                rel="noopener noreferrer"
                className="text-champagne underline decoration-gold/50 hover:text-gold"
              >
                Kaggle Terms of Use
              </a>{" "}
              for educational and non-commercial research.
            </p>

            <p className="mt-5 font-mono text-[11px] uppercase tracking-[0.18em] text-champagne">
              Archival Photography Provenance
            </p>
            <ul className="mt-2 space-y-2 text-xs text-ivory/80">
              {provenance.map((img) => (
                <li key={img.local_path}>
                  <a
                    href={img.commons_page}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-champagne underline decoration-gold/40 hover:text-gold"
                  >
                    {img.commons_title}
                  </a>{" "}
                  — {img.author}, {img.date} ({img.license}).
                </li>
              ))}
            </ul>
            <p className="mt-4 font-mono text-[10px] uppercase tracking-wider text-slateMuted">
              Chapters: 00 Prologue · 01–02 Manifest &amp; Outcomes · 03 Comparison Lab · 04–09 Deep
              Dive · 10–12 Archive &amp; Final Verdict
            </p>
          </div>
        </div>
      </footer>

      <EvidenceDrawer item={activeEvidence} onClose={() => setActiveEvidence(null)} />
    </div>
  );
}
