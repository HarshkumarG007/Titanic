# Persistent Project Memory — Titanic Survival Prediction

## 1. Project Overview
* **Workspace:** `C:\Users\Lenovo\Downloads\titanic`
* **Goal:** Maximize genuine, leak-free Titanic survival prediction accuracy and Kaggle Public Leaderboard score while upholding full production engineering standards.
* **Entrypoints:** [`titanic_pipeline.py`](../titanic_pipeline.py) (local CLI script) and [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb) (executed Kaggle-ready notebook).

## 2. Current Development Phase & Status
* **Active Phase:** Phase 19 Portfolio Release Complete — Live at [`https://titanic-five-omega.vercel.app`](https://titanic-five-omega.vercel.app) (`prj_Lxr6Hz1F9SLSWzcQmGEPKAOQaR53`, `HTTP 200` unauthenticated on production `.vercel.app` domain; `ssoProtection: preview` keeps preview builds private; zero custom domain needed), dynamic `VERCEL_PROJECT_PRODUCTION_URL` metadata/robots/sitemap active, CSP/HSTS headers verified, `Next.js 16.5.0` + `ESLint 9` (`0` audit advisories), WAI-ARIA keyboard/AXTree QA passing, and Phase 18 Kaggle experiments complete (`0.79186` champion preserved).
* **Overall Status:** ML Pipeline (`0.79186` Public LB) & `submission.csv` preserved untouched; `atlantic_archive_v1.json`, `atlantic_archive_core_v2.json` (`172,624` bytes), and `passenger_manifest_v2.json` (`363,384` bytes) independently reproduced from raw CSVs + SciPy/statsmodels contracts; Next.js `16.5.0` (`Turbopack`) + `ESLint 9.39.5` verified cleanly (`0` vulnerabilities, `0` lint/TS/Python issues); SEO/OpenGraph/CSP verified HTTP `200`; Playwright Chrome audit clean across 5 viewports (`0px` overflow, `723/723` visible contrast pass, `0` errors).

## 3. Completed Tasks (Verified)
* Verified dataset audit: `train.csv` (`891×12`, `38.38%` survival, `0` duplicates), `test.csv` (`418×11`, `0` duplicates), `gender_submission.csv` (`418×2`, `36.36%` survival).
* Implemented & verified 4-stage pipeline (`run_baseline_stage`, `run_eda_stage`, `_evaluate_regime_cv`, `run_advanced_pipeline_stage`, `run_verify_and_submit_stage`) + mirrored [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb).
* Completed Phase 3 hygiene: pinned [`requirements.txt`](../requirements.txt), initialized Git (`git init`) with [`.gitignore`](../.gitignore), suppressed `catboost_info/` via `allow_writing_files=False`, and deleted stale `catboost_info/`.
* Completed Phase 12–13 QA: created [`tests/test_titanic_pipeline.py`](../tests/test_titanic_pipeline.py) (`4/4` passing), fixed all `ruff` and `mypy` issues (`0` errors).
* Completed Phase 14–15 Kaggle iterations (`ref: 59457892` **`Routed Regime Ensemble + TicketPrefixKey`**: **`0.79186`** Public LB).
* Completed **Phase 16 — 6-Stage Deep EDA Investigation**:
  * Stage 1: Audited repo, stack, and approved isolated [`src/eda/`](../src/eda) architecture.
  * Stage 2 ([`data_quality.py`](../src/eda/data_quality.py)): Audited `891×12` / `418×11`, `0` duplicates, `4` homonym rows, `Age` Class-3 MAR vs. `Cabin` selection, and generated figures `01`–`03` + report `01`.
  * Stage 3 ([`relationship_analysis.py`](../src/eda/relationship_analysis.py)): Computed Cramér's V, Odds Ratios, 2,000x bootstrap CIs, BH-FDR, VIF collinearity, CMH `Embarked` stratification, and generated figures `04`–`07` + report `02`.
  * Stage 4 ([`multivariate_discovery.py`](../src/eda/multivariate_discovery.py)): Resolved Class-3 `FarePerPerson Q4` solo-male paradox, PCA/K-Means stability (`ARI=0.9875`), ticket-network permutation homophily (`63.4%` vs `42.8%`, `p=0.0000`, `assort=0.5075`), OOF GB SHAP (`AUC=0.8886`), and generated figures `08`–`10` + report `03`.
  * Stage 5 ([`interactive_and_story.py`](../src/eda/interactive_and_story.py)): Generated 3 offline Plotly HTMLs (`reports/interactive/01`–`03`), synthesis reports `04`–`05`, and executed narrative notebook [`notebooks/titanic_deep_eda.ipynb`](../notebooks/titanic_deep_eda.ipynb).
  * Stage 6: Critical QA check across all notebooks/reports/figures + synchronized `docs/`.
* Completed **Phase 17 — Controlled Deep EDA ML Handoff Ablations** ([`06_ml_handoff_ablation_benchmark.md`](../reports/findings/06_ml_handoff_ablation_benchmark.md), strictly read-only without touching `submission.csv`):
  * Tested VIF pruning (`H1`), EDA domain interactions (`H2`, `H3`), `Core-6` orthogonal blend (`H4`), peer smoothing `alpha=4.0` (`H5`), and OOF logistic stacking across `10-Fold StratifiedKFold`, `3×10 RepeatedStratifiedKFold`, and `10-Fold StratifiedGroupKFold(Ticket)`.
  * Confirmed VIF pruning + interactions lifted `LogisticRegression` `+0.0079` (`0.8245` -> `0.8324`), and `Core-6` (`H4`) achieved best `3×10` AUC (`0.8970`) and LogLoss (`0.3590` vs `0.3612`), while baseline `All-8` (`Ctrl`) kept highest binary `0.50` accuracy (`0.8586` 10f / `0.8526` `3×10` / `0.8451` `SGKF10`) and equal voting beat nested stacking (`0.8504`).
  * Verified auxiliary `outputs/submission_h4_core6.csv` on Kaggle (`ref: 59459112`) $\rightarrow$ `0.78947` (`1` diff vs champion `submission.csv` `0.79186`), proving empirically why `All-8` bagging remains champion.
* Created initial baseline Git commit on `main` (`85dce96`, `62` files), follow-up commit (`8713f04`, `6` files), and updated [`README.md`](../README.md) with Deep EDA & ablation highlights.
* Completed **Phase 18 — OOF Error Forensics & `>0.79186` Candidate Design** ([`07_error_forensics_and_new_candidates.md`](../reports/findings/07_error_forensics_and_new_candidates.md)):
  * Exposed top OOF failure clusters (`Male P3 FN=35` incl. shared `Ticket 1601`, `Male P1 FN=32`, and `Female P3 HasPeerWCG=0 FP=22 vs FN=5`) plus lagging base learners (`ExtraTrees 0.8421`, `XGBoost 0.8444`).
  * Validated **`C1b (Top-6 w/ RF)`** across `50` folds (`5×10` Acc **`0.8557`** vs `0.8527`, `AUC 0.8957`, `SGKF10` **`0.8474`**) and **`C6 (Top-6 w/ RF + Forensic Slices)`** (`10f` Acc **`0.8620`**, `5×10 Struct Acc` **`0.8415`**, `5×10` `LL 0.3596`, changing `8` test rows vs `0.79186` champion).

* Completed **Phase 19 — Atlantic Archive Stage 5 Prototype (`web/` & `src/eda/export_web_archive.py`)**:
  * Compiled schema-versioned `web/src/data/atlantic_archive_v1.json` (`315,028` bytes), explicitly isolating `train.csv` (`891`) from unlabeled `test.csv` (`418`) and full voyage uncertainty.
  * Downloaded verified public-domain 1912 Wikimedia archival plates (`rms-titanic-departure-1912.jpg`, `titanic-southampton-dock-1912.jpg`) with provenance JSON.
  * Built `web/` (`Next.js 15 App Router`, `Tailwind CSS`, accessible custom SVG charts, CSS motion w/ `prefers-reduced-motion`): Chapter 00 Hero, Chapters 01–02 Manifest & Outcomes + Archival Plate Spotlight + Interactive Distribution Explorer (`Missing Age n=177` explicit), Chapter 03 Survival Comparison Laboratory (5 curated presets, custom cohorts, disjointness & small-N guardrails, empty-state guards, dynamic Fisher exact + Wilson CI Evidence Drawer).
  * Verified `< 1e-9` Python-vs-Node numerical parity across [`tests/test_web_archive_contract.py`](../tests/test_web_archive_contract.py) (`14/14` `pytest`) and built `web/` cleanly (`116 kB` static First Load JS).

* Completed **Stage 8 — Independent Release Audit & Deployment Readiness** ([`08_stage8_release_audit_report.md`](../reports/findings/08_stage8_release_audit_report.md)):
  * **P0 Checksums, Determinism & Authorized Corrections:** Verified untouched SHA-256 checksums for `titanic_pipeline.py` & `submission.csv`; proved deterministic export equivalence (`run1 == run2 == disk`); applied authorized Ch 06 (`77.3%–100.0% per size bin; 87.1% (54/62) overall`) and Ch 12 (`2nd-class males >12 years: 6.7% (6/90)` preserving `>18` `6/84 = 7.1%` distinction) precision updates cleanly.
  * **P0 Security & Nested PostCSS Investigation:** Hardened `web/next.config.ts` with CSP (`default-src 'self'`), `nosniff`, `DENY`, `Referrer-Policy`, and `Permissions-Policy`; added `rel="noopener noreferrer"`; checked `pip check` (`0` broken); mapped `next@15.5.29` -> exact pin `postcss@8.4.31` (`prod` tree, `0` compatible Next 15 patches; Next `16.5.0` is first release with `postcss@8.5.23`), tracking residual static-build risk in `docs/security.md`.
  * **P1 Accessibility & Performance:** Fixed `"◆ Cohort A"` contrast (`2.93:1` -> `#1F6A57` `5.63:1`, `743/743` `100%` computed AA pass); implemented modal focus trap & focus restoration in `EvidenceDrawer` & `ArchiveNav` + `aria-live="polite"`; verified CWV (`TTFB 6 ms`, `FCP/LCP 520 ms`, `CLS 0`, `50.9 KB` gzip HTML) + below-the-fold lazy loading + exact `1920×1412` / `1920×1206` provenance dimensions.
  * **P1 Config:** Added `web/vercel.json` & `web/.env.example` for configurable Vercel deployment without deploying externally.
  * Audited every statistical claim independently from raw `train.csv` and `test.csv`: corrected Ch 05 global Age MI/`|Spearman|` from `Age_imputed (891)` to strict observed `Age (n=714)` (`|Spearman|=0.0526`, `MI=0.0227`, exact male `<=12` Fisher `p=3.90e-7`); added `1,000x` `(Pclass×Sex)`-conditioned network permutation baseline (`46.0%` vs `63.4%` actual, `p < 0.001`) alongside `43.1%` unconditional null; eliminated `round(rate * n)` reconstruction in Ch 06/07/09; documented combined `1,309`-row label-free manifest `TicketGroupSize` divisors in Ch 07; added 6-stratum `(Pclass×Sex)` CMH (`OR=1.870 p=0.0058`) & consistent `n=889`/`n=812` denominators in Ch 08; replaced overbroad MAR phrasing in Ch 09 with exact `AgeMissing CMH(Pclass×Sex) OR=0.931 (p=0.753)` vs `CabinMissing CMH OR=0.398 (p=0.0039)`, sex skew disclosures (`70.0%` male in Class-1 Age missing), and non-rejection != proof caveats.
  * Fixed broken Ch 04 Evidence Drawer key (`sex_gap` -> `sex_and_class`), resolved all light/dark WCAG AA palette contrasts (`perishedDark #DF948D`, `perishedInk #8B3224`, `Outcome Unknown #425260`, light-card `text-ocean`), split SSR JSON from Ch 10 async manifest (`/data/passenger_manifest_v2.json`), and added `/opengraph-image`, `/robots.txt`, `/sitemap.xml`, and `next.config.ts` caching/security headers.

## 4. Pending / Optional Tasks
* All engineering, ML, EDA, Next.js 16, security, attribution, and `.vercel.app` portfolio deployment milestones are complete. Optional manual human screen-reader (NVDA/VoiceOver) listening on [`https://titanic-five-omega.vercel.app`](https://titanic-five-omega.vercel.app) can be performed anytime; `9` daily Kaggle submissions remain (`2026-12-15`).

## 5. Important Technical Decisions (`docs/decisions.md`)
* `ADR-001`–`ADR-006`: Fold-isolated `TitanicFeatureEngineer` (`NameLen` pruned), `gate_wcb_only=True` preventing `PeerWCG_Rate` from bleeding onto adult men, `Ticket` $\rightarrow$ `CohortKey` $\rightarrow$ `PrefixKey` fallback with self-exclusion prior to group selection, and `Routed Regime Ensemble` routing `HasPeerWCG == 1` to `Cohort-Aware All-8` and `HasPeerWCG == 0` to `Structural-Only All-8`.

* `ADR-007` (`docs/decisions.md`): Isolated [`src/eda/`](../src/eda) package, `statsmodels.lowess(it=0)` binary target fix, observed-vs-imputed transparency in Plotly scatter, and offline-bundled Plotly HTMLs.
* `ADR-008` (`docs/decisions.md`): Decoupled Python JSON compiler (`export_web_archive.py`) + custom lightweight `Next.js 16.5.0 (Turbopack)` *Atlantic Archive* frontend (`web/`, `eslint@9.39.5`, `0` npm audit advisories via `postcss@8.5.23`) with SciPy-parity contract tests.

## 6. Known Issues & Resolutions
* **[RESOLVED] Fold OHE Shape Mismatch & `catboost_info/` Pollution:** Aligned importances via `pd.Series`; disabled runtime logging (`allow_writing_files=False`).
* **[RESOLVED] `NameLen`, Cross-Gender WCG Leakage & Sequential Tickets:** Pruned `NameLen`, added `gate_wcb_only=True`, added `TicketPrefixKey`, achieving **`0.79186`** LB.
* **[RESOLVED] `LOWESS` Flattening Binary Survival Curves (`it=3`):** Iteratively reweighted robust smoothing zeroed binary `0/1` male curves; switched to `it=0`.
* **[RESOLVED] Matplotlib Missing `∝` Glyph Warning & Windows `tabulate` Optionality:** Switched plot strings to ASCII `~` and added internal `_df_to_markdown` helper.

## 7. Lessons Learned
* Testing `GroupKFold(Ticket)` alongside `StratifiedKFold` surfaced both why `Routed Regime Ensemble` beat blending (`0.79186`) and why `0.5075` shared-ticket assortativity inflates naive random splits unless audited under group folds.
* Stratifying seemingly intuitive effects (marginal `Age`, young girls `<=12`, Class-3 `FarePerPerson Q4`, raw `Embarked C vs S`) prevents false causal narratives driven by compositional confounding.
* Controlled CV ablations (`Phase 17`) proved linear models gain materially (`+0.0079`) from VIF pruning + explicit domain interactions and `Core-6` reduces `LogLoss` (`0.3590`), whereas equal-weight blending still beats meta-stacking and `All-8` maintains peak hard-threshold accuracy.
* Forensic OOF slicing (`Phase 18`) isolated why keeping `RandomForest` while dropping noisy `ExtraTrees` + `XGBoost` (`C1b`) improved `5×10` CV (`+0.0030`) and `SGKF10` (`+0.0023`), while forensic slice indicators (`MaleP1_ObsLe40`, `FemaleP3_SoloS`, `FemaleP3_HighFarePP`) drove `Struct Acc` to `0.8415`.
* Rendered Visual QA (`Stage 5.1`) caught both a genuine scientific boundary bug (`+ 1e-15` distortion on extreme Fisher exact `6.46e-60` tests missed by `abs_tol=1e-9`) and responsive SVG/header grid overflow on `375px` mobile screens—proving real browser rendering QA is indispensable.

## 8. Blockers & Next Recommended Step
* **Blockers:** None.
* **Next Step:** Ready for your review; optionally run `git add` / `git commit` if you want a baseline Git commit created.
