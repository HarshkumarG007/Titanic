"use client";

import React, { useEffect, useMemo, useState } from "react";
import type {
  AtlanticArchivePayload,
  PassengerManifestBundle,
  TestManifestRecord,
  TrainManifestRecord,
} from "@/lib/types";
import { ScrollReveal } from "./ScrollReveal";

interface Chapter10To12Props {
  data: AtlanticArchivePayload;
}

const PAGE_SIZE = 12;

export function Chapter10To12ArchiveAndVerdict({ data }: Chapter10To12Props) {
  const { evidence_room, final_verdict } = data;
  const [manifestData, setManifestData] = useState<PassengerManifestBundle | null>(null);
  const [manifestError, setManifestError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/data/passenger_manifest_v2.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<PassengerManifestBundle>;
      })
      .then((bundle) => {
        if (!cancelled) setManifestData(bundle);
      })
      .catch((err) => {
        if (!cancelled) setManifestError(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const records: TrainManifestRecord[] = useMemo(
    () => manifestData?.records ?? [],
    [manifestData],
  );
  const test_records: TestManifestRecord[] = useMemo(
    () => manifestData?.test_records ?? [],
    [manifestData],
  );

  const [splitMode, setSplitMode] = useState<"train" | "test">("train");
  const [searchQuery, setSearchQuery] = useState("");
  const [pclassFilter, setPclassFilter] = useState<"all" | "1" | "2" | "3">("all");
  const [sexFilter, setSexFilter] = useState<"all" | "female" | "male">("all");
  const [outcomeFilter, setOutcomeFilter] = useState<"all" | "1" | "0">("all");
  const [page, setPage] = useState(1);

  const filteredRecords = useMemo(() => {
    const source: (TrainManifestRecord | TestManifestRecord)[] =
      splitMode === "train" ? records : test_records;
    const q = searchQuery.trim().toLowerCase();

    return source.filter((r) => {
      if (pclassFilter !== "all" && String(r.pclass) !== pclassFilter) return false;
      if (sexFilter !== "all" && r.sex !== sexFilter) return false;
      if (splitMode === "train" && outcomeFilter !== "all" && String(r.survived) !== outcomeFilter) {
        return false;
      }
      if (
        q &&
        !r.name.toLowerCase().includes(q) &&
        !r.ticket.toLowerCase().includes(q) &&
        !r.cabin.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [splitMode, records, test_records, searchQuery, pclassFilter, sexFilter, outcomeFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredRecords.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageRows = filteredRecords.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  const handleResetFilters = () => {
    setSearchQuery("");
    setPclassFilter("all");
    setSexFilter("all");
    setOutcomeFilter("all");
    setPage(1);
  };

  return (
    <>
      {/* CHAPTER 10 · THE PASSENGER ARCHIVE (MANIFEST LEDGER) */}
      <section
        id="chapter-10"
        aria-labelledby="ch10-heading"
        className="border-b border-atlantic/15 bg-paper py-20 text-midnight sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/50 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
                Chapter 10 · The Passenger Archive
              </p>
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Dataset split ledger toggle">
                <button
                  type="button"
                  aria-pressed={splitMode === "train"}
                  onClick={() => {
                    setSplitMode("train");
                    setPage(1);
                  }}
                  className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                    splitMode === "train"
                      ? "border-midnight bg-midnight text-champagne"
                      : "border-atlantic/25 bg-ivory text-atlantic hover:border-gold"
                  }`}
                >
                  Labeled Train ({records.length || data.dataset_scope.train_labeled_n})
                </button>
                <button
                  type="button"
                  aria-pressed={splitMode === "test"}
                  onClick={() => {
                    setSplitMode("test");
                    setOutcomeFilter("all");
                    setPage(1);
                  }}
                  className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.12em] transition-colors ${
                    splitMode === "test"
                      ? "border-midnight bg-midnight text-champagne"
                      : "border-atlantic/25 bg-ivory text-atlantic hover:border-gold"
                  }`}
                >
                  Unlabeled Test ({test_records.length || data.dataset_scope.test_unlabeled_n})
                </button>
              </div>
            </div>

            <div className="mt-10 max-w-3xl">
              <h2
                id="ch10-heading"
                className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
              >
                Inspect Individual Manifest Records — With Zero Inferred Test Outcomes.
              </h2>
              <p className="mt-4 text-base leading-relaxed text-midnight/85">
                Every aggregate pattern traces back to named passengers and ticket strings. Search
                all 891 labeled training observations or switch cleanly to the 418 unlabeled{" "}
                <code className="font-mono text-xs">test.csv</code> competition records from the{" "}
                <a
                  href="https://www.kaggle.com/competitions/titanic/data"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-medium text-ocean underline decoration-gold/60 hover:text-midnight"
                >
                  Kaggle Titanic dataset
                </a>{" "}
                (Will Cukierski, 2012; upstream <code className="font-mono text-xs">titanic3</code>{" "}
                curation by Thomas Cason &amp; Frank Harrell)—where test outcome remains strictly
                sealed as <strong className="font-mono">Outcome Unknown</strong>.
              </p>
            </div>

            {splitMode === "test" && (
              <div
                role="status"
                className="mt-6 border-l-4 border-ocean bg-ivory px-4 py-3 text-sm text-midnight"
              >
                <strong>Test Split Safeguard Active:</strong> These{" "}
                {test_records.length || data.dataset_scope.test_unlabeled_n} rows belong
                to the unlabeled Kaggle evaluation split. Survival outcomes are absent and never
                imputed or inferred.
              </div>
            )}

            {/* Filter controls */}
            <div className="mt-6 grid gap-3 border border-atlantic/20 bg-ivory p-4 sm:grid-cols-2 lg:grid-cols-5">
              <label className="flex flex-col gap-1 text-[11px] lg:col-span-2">
                <span className="font-mono uppercase tracking-wider text-atlantic/75">
                  Search Name / Ticket / Cabin
                </span>
                <input
                  type="search"
                  value={searchQuery}
                  placeholder="e.g. Astor, Sage, 19950..."
                  onChange={(e) => {
                    setSearchQuery(e.target.value);
                    setPage(1);
                  }}
                  className="border border-atlantic/25 bg-paper px-3 py-1.5 text-xs text-midnight placeholder:text-atlantic/45"
                />
              </label>

              <label className="flex flex-col gap-1 text-[11px]">
                <span className="font-mono uppercase tracking-wider text-atlantic/75">Class</span>
                <select
                  aria-label="Archive filter by class"
                  value={pclassFilter}
                  onChange={(e) => {
                    setPclassFilter(e.target.value as "all" | "1" | "2" | "3");
                    setPage(1);
                  }}
                  className="border border-atlantic/25 bg-paper px-2.5 py-1.5 text-xs text-midnight"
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
                  aria-label="Archive filter by sex"
                  value={sexFilter}
                  onChange={(e) => {
                    setSexFilter(e.target.value as "all" | "female" | "male");
                    setPage(1);
                  }}
                  className="border border-atlantic/25 bg-paper px-2.5 py-1.5 text-xs text-midnight"
                >
                  <option value="all">All</option>
                  <option value="female">Female</option>
                  <option value="male">Male</option>
                </select>
              </label>

              <label className="flex flex-col gap-1 text-[11px]">
                <span className="font-mono uppercase tracking-wider text-atlantic/75">Outcome</span>
                <select
                  aria-label="Archive filter by outcome"
                  disabled={splitMode === "test"}
                  value={splitMode === "test" ? "all" : outcomeFilter}
                  onChange={(e) => {
                    setOutcomeFilter(e.target.value as "all" | "1" | "0");
                    setPage(1);
                  }}
                  className="border border-atlantic/25 bg-paper px-2.5 py-1.5 text-xs text-midnight disabled:opacity-50"
                >
                  <option value="all">
                    {splitMode === "test" ? "Outcome Unknown (Test)" : "All Outcomes"}
                  </option>
                  <option value="1">Survived (1)</option>
                  <option value="0">Perished (0)</option>
                </select>
              </label>
            </div>

            {/* Responsive Passenger Ledger Table */}
            <p className="mt-4 font-mono text-[10px] uppercase tracking-wider text-ocean sm:hidden">
              Swipe horizontally across table columns &rarr;
            </p>
            <div className="mt-2 overflow-x-auto border border-atlantic/20 bg-ivory sm:mt-4">
              <table className="w-full min-w-[680px] text-left text-xs">
                <thead className="border-b border-gold/40 bg-midnight font-mono text-[10px] uppercase tracking-wider text-champagne">
                  <tr>
                    <th className="px-3.5 py-3">ID</th>
                    <th className="px-3.5 py-3">Passenger Name</th>
                    <th className="px-3.5 py-3">Class</th>
                    <th className="px-3.5 py-3">Sex / Age</th>
                    <th className="px-3.5 py-3">Ticket (Grp)</th>
                    <th className="px-3.5 py-3">Fare / Person</th>
                    <th className="px-3.5 py-3">Outcome</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-atlantic/10">
                  {manifestData === null ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-8 text-center font-mono text-atlantic/80">
                        {manifestError
                          ? `Failed to load passenger manifest (${manifestError}).`
                          : "Loading full 1,309-row passenger ledger..."}
                      </td>
                    </tr>
                  ) : pageRows.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-8 text-center text-atlantic/75">
                        No passenger rows match current filters.{" "}
                        <button
                          type="button"
                          onClick={handleResetFilters}
                          className="ml-2 underline hover:text-midnight"
                        >
                          Clear Filters
                        </button>
                      </td>
                    </tr>
                  ) : (
                    pageRows.map((row) => (
                      <tr key={row.id} className="hover:bg-paper/70">
                        <td className="px-3.5 py-2.5 font-mono text-atlantic/75">#{row.id}</td>
                        <td className="px-3.5 py-2.5 font-medium text-midnight">
                          {row.name}
                          <span className="ml-1.5 font-mono text-[10px] text-atlantic/65">
                            · {row.embarked}
                          </span>
                        </td>
                        <td className="px-3.5 py-2.5 font-mono">P{row.pclass}</td>
                        <td className="px-3.5 py-2.5 font-mono">
                          {row.sex} · {row.age === null ? "Missing" : `${row.age}y`}
                        </td>
                        <td className="px-3.5 py-2.5 font-mono text-atlantic/85">
                          {row.ticket} ({row.ticketGroupSize}x)
                        </td>
                        <td className="px-3.5 py-2.5 font-mono">
                          {row.farePerPerson === null ? "Missing" : `£${row.farePerPerson.toFixed(2)}`}
                        </td>
                        <td className="px-3.5 py-2.5">
                          {row.survived === null ? (
                            <span className="inline-block border border-[#425260]/45 bg-paper px-2 py-0.5 font-mono text-[10px] uppercase text-[#425260]">
                              Outcome Unknown
                            </span>
                          ) : row.survived === 1 ? (
                            <span className="inline-block border border-survived/50 bg-survived/15 px-2 py-0.5 font-mono text-[10px] uppercase text-[#1F6A57]">
                              Survived
                            </span>
                          ) : (
                            <span className="inline-block border border-perishedInk/45 bg-perished/10 px-2 py-0.5 font-mono text-[10px] uppercase text-perishedInk">
                              Perished
                            </span>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            {/* Pagination footer */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-3 font-mono text-xs text-atlantic/80">
              <span>
                Showing {filteredRecords.length === 0 ? 0 : (safePage - 1) * PAGE_SIZE + 1}–
                {Math.min(safePage * PAGE_SIZE, filteredRecords.length)} of {filteredRecords.length}{" "}
                matching records ({splitMode === "train" ? "Labeled Train" : "Unlabeled Test"})
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={safePage <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="border border-atlantic/25 bg-ivory px-3 py-1 disabled:opacity-40"
                >
                  Prev
                </button>
                <span>
                  Page {safePage} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={safePage >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="border border-atlantic/25 bg-ivory px-3 py-1 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </ScrollReveal>
        </div>
      </section>

      {/* CHAPTER 11 · THE EVIDENCE ROOM (UNSUPERVISED & OOF MODEL ATTRIBUTION) */}
      <section
        id="chapter-11"
        aria-labelledby="ch11-heading"
        className="border-b border-atlantic/15 bg-ivory py-20 text-midnight sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-gold/40 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-ocean">
                Chapter 11 · The Evidence Room
              </p>
              <span className="font-mono text-[11px] text-atlantic/80">
                5-Fold Stratified GB OOF AUC = {evidence_room.cv5_gb_mean_auc.toFixed(4)} · K-Means ARI ={" "}
                {evidence_room.kmeans_bootstrap_ari.toFixed(4)}
              </span>
            </div>

            <div className="mt-10 max-w-3xl">
              <h2
                id="ch11-heading"
                className="font-serif text-4xl font-medium leading-[1.1] text-midnight sm:text-5xl"
              >
                Statistical Tables, Unsupervised Clusters, and SHAP Attribution Converge.
              </h2>
              <p className="mt-4 text-base leading-relaxed text-midnight/85">
                When unsupervised K-Means (<code className="font-mono text-xs">k={evidence_room.best_k}</code>,
                fit completely <strong>without Survival labels</strong> across 4 PCA components explaining{" "}
                {evidence_room.pca_var_4_pct}% of standardized feature variance with bootstrap ARI ={" "}
                {evidence_room.kmeans_bootstrap_ari.toFixed(4)}) and an exploratory 5-fold Gradient
                Boosting model (AUC = {evidence_room.cv5_gb_mean_auc.toFixed(4)} without test labels)
                rank the same multivariate axes prominently, both methods agree on{" "}
                <strong>predictive statistical associations</strong> among collinear covariates—not
                causal mechanisms or grouped-CV bounds.
              </p>
            </div>

            <div className="mt-10 grid gap-8 lg:grid-cols-12 lg:items-start">
              {/* Unsupervised Archetypes */}
              <div className="min-w-0 space-y-4 lg:col-span-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                  Unsupervised K-Means Passenger Archetypes (k = {evidence_room.best_k})
                </p>
                {evidence_room.clusters.map((cl) => (
                  <div key={cl.cluster} className="border border-atlantic/20 bg-paper p-5">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-serif text-xl text-midnight">
                        Cluster {cl.cluster}{" "}
                        <span className="font-mono text-xs text-atlantic/75">(n={cl.n})</span>
                      </span>
                      <span
                        className={`font-mono text-base font-semibold ${
                          cl.survival_rate >= 0.5 ? "text-[#1F6A57]" : "text-[#8B3224]"
                        }`}
                      >
                        {(cl.survival_rate * 100).toFixed(1)}% post-hoc survival
                      </span>
                    </div>
                    <p className="mt-2 font-mono text-xs text-atlantic/85">
                      Female {(cl.pct_female * 100).toFixed(1)}% · Mean Class {cl.mean_pclass.toFixed(2)} ·
                      Mean Age {cl.mean_age.toFixed(1)}y · Med Fare/Person £{cl.median_fare_pp.toFixed(2)} ·
                      HasCabin {(cl.pct_has_cabin * 100).toFixed(1)}%
                    </p>
                  </div>
                ))}
              </div>

              {/* OOF SHAP vs Permutation AUC Drop */}
              <div className="min-w-0 border border-atlantic/20 bg-paper p-6 lg:col-span-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-ocean">
                  Out-of-Fold Feature Importance (Mean |SHAP| vs. Perm AUC Drop)
                </p>
                <div className="mt-4 space-y-3">
                  {evidence_room.importance_comparison.slice(0, 8).map((feat) => {
                    const maxShap = Math.max(
                      0.1,
                      evidence_room.importance_comparison[0]?.mean_abs_shap ?? 1.27,
                    );
                    return (
                      <div key={feat.feature} className="text-xs">
                        <div className="flex justify-between font-mono">
                          <span className="font-semibold text-midnight">{feat.feature}</span>
                          <span className="text-ocean">
                            |SHAP| {feat.mean_abs_shap.toFixed(3)} · &Delta;AUC{" "}
                            {(feat.perm_auc_drop * 100).toFixed(1)} pp
                          </span>
                        </div>
                        <div className="mt-1 h-2.5 w-full bg-ivory">
                          <div
                            className="h-full bg-ocean"
                            style={{ width: `${(feat.mean_abs_shap / maxShap) * 100}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
                <p className="mt-5 border-l-2 border-gold pl-3 text-xs leading-relaxed text-atlantic/85">
                  {evidence_room.reproducibility_note}
                </p>
              </div>
            </div>
          </ScrollReveal>
        </div>
      </section>

      {/* CHAPTER 12 · THE FINAL VERDICT (THREE-TIER EVIDENCE SYNTHESIS) */}
      <section
        id="chapter-12"
        aria-labelledby="ch12-heading"
        className="border-b border-gold/30 bg-midnight py-20 text-ivory sm:py-28"
      >
        <div className="mx-auto max-w-6xl px-5 sm:px-8">
          <ScrollReveal>
            <div className="border-b border-gold/25 pb-4">
              <p className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
                Chapter 12 · The Final Verdict
              </p>
            </div>

            <div className="mt-10 max-w-3xl">
              <h2
                id="ch12-heading"
                className="font-serif text-4xl font-medium leading-[1.1] text-ivory sm:text-5xl"
              >
                What the Evidence Establishes — And Where Uncertainty Remains.
              </h2>
              <p className="mt-4 text-base leading-relaxed text-ivory/85">
                Sound scientific investigation separates hard mathematical survival differences from
                historical context and overfitted myths. Below stands the three-tier synthesis
                of all 891 labeled training observations.
              </p>
            </div>

            <div className="mt-10 grid gap-6 lg:grid-cols-3">
              {/* Tier 1: Established */}
              <div className="min-w-0 border border-survived/50 bg-atlantic/75 p-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-survived">
                  I · Established Findings
                </p>
                <div className="mt-4 space-y-5">
                  {final_verdict.established.map((item) => (
                    <article key={item.title} className="border-t border-ivory/10 pt-3.5 first:border-0 first:pt-0">
                      <h3 className="font-serif text-lg text-ivory">{item.title}</h3>
                      <p className="mt-1 font-mono text-[11px] text-champagne">{item.evidence}</p>
                      <p className="mt-1.5 text-xs leading-relaxed text-ivory/80">
                        {item.interpretation}
                      </p>
                    </article>
                  ))}
                </div>
              </div>

              {/* Tier 2: Plausible Context */}
              <div className="min-w-0 border border-gold/60 bg-atlantic/75 p-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-gold">
                  II · Plausible Context
                </p>
                <div className="mt-4 space-y-5">
                  {final_verdict.plausible_context.map((item) => (
                    <article key={item.title} className="border-t border-ivory/10 pt-3.5 first:border-0 first:pt-0">
                      <h3 className="font-serif text-lg text-ivory">{item.title}</h3>
                      <p className="mt-1 font-mono text-[11px] text-champagne">{item.evidence}</p>
                      <p className="mt-1.5 text-xs leading-relaxed text-ivory/80">
                        {item.interpretation}
                      </p>
                    </article>
                  ))}
                </div>
              </div>

              {/* Tier 3: Refuted or Unresolved */}
              <div className="min-w-0 border border-perished/55 bg-atlantic/75 p-6">
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-perishedDark">
                  III · Refuted or Unresolved Limits
                </p>
                <div className="mt-4 space-y-5">
                  {final_verdict.refuted_or_unresolved.map((item) => (
                    <article key={item.title} className="border-t border-ivory/10 pt-3.5 first:border-0 first:pt-0">
                      <h3 className="font-serif text-lg text-ivory">{item.title}</h3>
                      <p className="mt-1 font-mono text-[11px] text-champagne">{item.evidence}</p>
                      <p className="mt-1.5 text-xs leading-relaxed text-ivory/80">
                        {item.interpretation}
                      </p>
                    </article>
                  ))}
                </div>
              </div>
            </div>
          </ScrollReveal>
        </div>
      </section>
    </>
  );
}
