# Development Roadmap — Titanic Survival Prediction

> **Execution Rule:** Complete **one authorized task at a time** upon explicit user instruction. Do not autonomously execute future pending tasks.

Status Legend: `[x]` `COMPLETED` | `[ ]` `NOT STARTED` | `IN PROGRESS` | `BLOCKED`

---

## Phase 1: Project Understanding & Repository Discovery
* [x] `COMPLETED` Inspect workspace files, CSV schemas, Python environment, and Git status (`C:\Users\Lenovo\Downloads\titanic`).
* [x] `COMPLETED` Resolve scope conflict (`titanic` confirmed as sole target project in this directory).

## Phase 2: Requirements & Documentation Foundation
* [x] `COMPLETED` Create `docs/PRD.md`, `docs/architecture.md`, `docs/rules.md`, `docs/design.md`, `docs/task.md`, and `docs/memory.md`.
* [x] `COMPLETED` Create `docs/data_card.md`, `docs/decisions.md`, `docs/deployment.md`, `docs/methodology.md`, `docs/security.md`, and `docs/testing.md`.
* [x] `COMPLETED` Update `README.md` with documentation index and exact runtime versions without modifying code.

## Phase 3: Architecture & Environment Hygiene
* [x] `COMPLETED` **(P1)** Pin verified runtime and dev dependencies in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `matplotlib`, `seaborn`, `kaggle`, `pytest`, `ruff`, `mypy`).
* [x] `COMPLETED` **(P1)** Initialize Git repository (`git init`) and add `.gitignore` (excluding `catboost_info/`, `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`, credentials). *(Changes remain unstaged/uncommitted per Git safety rules unless user requests a commit.)*
* [x] `COMPLETED` **(P1)** Suppress `catboost_info/` root directory creation (`allow_writing_files=False`) in `titanic_pipeline.py` and `titanic_master_notebook.ipynb` and remove transient `catboost_info/` directory.

## Phase 4: Data Understanding & Exploration (Implemented Baseline Audit)
* [x] `COMPLETED` Verify dataset shapes (`train`: `891×12`, `test`: `418×11`), missingness counts, duplicate checks (`0` duplicates), and survival rates (`38.38%`).

## Phase 5: Data Preprocessing (Implemented Baseline Audit)
* [x] `COMPLETED` Implement leak-free `ColumnTransformer` preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside fold loops in `titanic_pipeline.py` and `titanic_master_notebook.ipynb`.

## Phase 6: Exploratory Data Analysis (Implemented Baseline Audit)
* [x] `COMPLETED` Implement `run_eda_stage` producing 4 diagnostic PNG charts (`outputs/eda_plots/01`–`04`) and `outputs/eda_summary.md`.

## Phase 7: Feature Engineering (Implemented Baseline Audit)
* [x] `COMPLETED` Implement `TitanicFeatureEngineer` (`Title`, fold-safe `Age`/`Fare` imputation, `FarePerPerson`, `FamilyGroup`, `Deck`, and Leave-One-Out `PeerWCG_Rate` with Laplace smoothing).

## Phase 8: Baseline Model Development (Implemented Baseline Audit)
* [x] `COMPLETED` Implement `run_baseline_stage` (`LogisticRegression` `0.8024` 10-fold, `RandomForest` `0.8305` 10-fold) and export `outputs/submission_baseline.csv`.

## Phase 9: Model Evaluation & Benchmarking (Implemented Baseline Audit)
* [x] `COMPLETED` Benchmark 8 model families + soft-vote ensembles (`All-8 Diverse Soft-Vote` achieving **`0.8507`** Acc, **`0.8946`** AUC, **`0.3653`** LogLoss) and save diagnostic plots `05`–`06`.

## Phase 10: Model Optimization & Repeated-CV Verification
* [x] `COMPLETED` **(P2)** Benchmark `Routed Regime Ensemble + TicketPrefixKey` (`NameLen` pruned, `gate_wcb_only=True`) across `3×10-fold` Repeated Stratified CV (**`0.8575`**, `LL = 0.3583`), `10-fold` Stratified CV (**`0.8586`**, `LL = 0.3595`), and `10-fold GroupKFold(Ticket)` (**`0.8272`**).

## Phase 11: Code Sharing & Script-Notebook Parity
* [x] `COMPLETED` **(P2)** Execute both `titanic_pipeline.py` and `titanic_master_notebook.ipynb` end-to-end and verify exact `submission.csv` == `outputs/submission_final.csv` parity via automated test.

## Phase 12: Testing & Validation (`pytest` Suite)
* [x] `COMPLETED` **(P1)** Create `tests/test_titanic_pipeline.py` and verify `4/4` `pytest` tests passing (data contracts, edge cases, LOO zero-leakage invariance proof, and submission parity).

## Phase 13: Security & Code Quality Review
* [x] `COMPLETED` **(P2)** Pass `python -m ruff check titanic_pipeline.py tests/` (`0` issues), `python -m mypy titanic_pipeline.py --ignore-missing-imports` (`0` issues), and zero-secret repository scan.

## Phase 14: Deployment & Kaggle Submission
* [x] `COMPLETED` **(P1)** Install `kaggle==2.2.5`, configure `%USERPROFILE%\.kaggle\access_token` outside repository, submit verified `submission.csv` (`Submission ref: 59456417` $\rightarrow$ `0.78468`), and establish CLI submission workflow.

## Phase 15: Monitoring & Iteration
* [x] `COMPLETED` **(P2)** Conduct CV-vs-LB generalization analysis (`StratifiedKFold` vs `GroupKFold(Ticket)`), prune `NameLen`, gate `PeerWCG_Rate` to `WomanOrBoy`, add `TicketPrefixKey` fallback, implement `Routed Regime Ensemble` (`ADR-006`), and submit `ref: 59457892` achieving **`0.79186`** Public LB (`+0.02871` vs prior `0.76315`).

## Phase 16: Elite Deep EDA, Statistical Investigation & Storytelling (`src/eda/`)
* [x] `COMPLETED` **(Stage 1)** Discovery & Planning: Audited repository, verified installed statistical/visualization stack, and defined non-destructive `src/eda/` + `reports/` architecture.
* [x] `COMPLETED` **(Stage 2)** Analytical Foundation: Built `src/eda/data_quality.py`, generated figures `01`–`03`, wrote `reports/findings/01_data_quality_and_univariate_report.md`, and verified `tests/test_eda_data_quality.py`.
* [x] `COMPLETED` **(Stage 3)** Relationship Investigation: Built `src/eda/relationship_analysis.py` (Cramér's V, Odds Ratios, 2,000x Bootstrap CIs, BH-FDR, VIF, CMH stratification), generated figures `04`–`07`, wrote report `02`, and verified `tests/test_eda_relationships.py`.
* [x] `COMPLETED` **(Stage 4)** Advanced Discovery: Built `src/eda/multivariate_discovery.py` (`LOWESS it=0`, Mutual Information, Class-3 Fare paradox resolution, PCA/K-Means `ARI=0.9875`, NetworkX ticket homophily `p=0.0000`, OOF GB SHAP), generated figures `08`–`10`, wrote report `03`, and verified `tests/test_eda_advanced.py`.
* [x] `COMPLETED` **(Stage 5)** Interactive Exploration & Storytelling: Built `src/eda/interactive_and_story.py`, created 3 offline Plotly HTML dashboards (`reports/interactive/01`–`03`), synthesis reports `04`–`05`, executed `notebooks/titanic_deep_eda.ipynb`, and verified `tests/test_eda_stage5.py`.
* [x] `COMPLETED` **(Stage 6)** Critical QA & Docs Sync: Audited cross-artifact consistency, verified `12/12` `pytest`, `0` `ruff`, and `0` `mypy` errors, and synchronized `docs/` + `README.md`.

## Phase 17: ML Handoff Hypothesis Testing (Controlled Ablations)
* [x] `COMPLETED` Evaluated VIF pruning (`H1`), EDA domain interactions (`H2`–`H3`), `Core-6` orthogonal blend (`H4`), peer smoothing `alpha=4.0` (`H5`), and OOF logistic stacking across `10f`, `3×10`, and `SGKF10` without modifying `titanic_pipeline.py` or `submission.csv` (documented in `reports/findings/06_ml_handoff_ablation_benchmark.md`).
* [x] `COMPLETED` Created initial baseline Git commit (`85dce96`, `62` files), submitted auxiliary `H4 Core-6` experiment (`outputs/submission_h4_core6.csv`, `ref: 59459112` $\rightarrow$ `0.78947` LB, preserving `0.79186` champion in `submission.csv`), and updated `README.md` + `docs/` with outcomes.

## Phase 18: OOF Error Forensics & `>0.79186` Candidate Design
* [x] `COMPLETED` Created follow-up Git commit (`8713f04`) and completed forensic OOF breakdown of the `0.79186` champion (`126` errors: `Female P3 Solo FP=22`, `Male P1 FN=32`, `Ticket 1601`, weak learners `ExtraTrees 0.8421` / `XGBoost 0.8444`).
* [x] `COMPLETED` Validated **`C1b (Top-6 w/ RF)`** (`5×10` Acc `0.8557`, `SGKF10` `0.8474`) and **`C6 (Top-6 w/ RF + Forensic Slices)`** (`10f` Acc `0.8620`, `5×10 Struct` `0.8415`, `8` test flips), documented in `reports/findings/07_error_forensics_and_new_candidates.md`.
* [x] `COMPLETED` **(Phase 18 Kaggle Experiment — Verified)** Generated `outputs/submission_c6.csv` (`3×10` bagged, `7` test flips) and submitted (`ref: 59908250` $\rightarrow$ **`0.78468` Public LB**); generated `outputs/submission_c1b_30f.csv` (`0` diffs across all `418` rows vs. champion `submission.csv`); preserved `0.79186` champion (`ref: 59457892`) intact (`9` daily submissions remaining).

## Phase 19: *TITANIC — BEYOND THE NUMBERS* (*The Atlantic Archive* Web Experience)
* [x] `COMPLETED` **(Stages 1–4)** Discovery, Design Research, Atlantic Archive Design System, Python Compiler + Next.js App Router Architecture & Roadmap approved with conditions.
* [x] `COMPLETED` **(Stage 5 Prototype Build & Contract Verification)** Built [`src/eda/export_web_archive.py`](../src/eda/export_web_archive.py), `web/` 3-Section Prototype (Ch 00 Hero, Ch 01–02 Manifest/Outcomes + Archival Spotlight + Population SVG Explorer, Ch 03 Comparison Lab + Live Evidence Drawer), public-domain 1912 imagery with provenance, `14/14` `pytest` (incl. `< 1e-9` TS-vs-Python parity), `ruff`, `mypy`, `tsc`, and `next build` (`116 kB`).
* [x] `COMPLETED` **(Stage 5.1 Visual QA & Refinement)** Inspected live `http://localhost:3000` via real Chrome Playwright across `1440×900`, `1366×768`, `768×1024`, `390×844`, and `375×812` + tested all presets, missing-Age filters, overlap/empty/small-N guardrails, reduced motion, and `Esc` drawer close; fixed `fisherExact2x2` `1e-15` underflow bias (`6.46e-60` exact match), fixed mobile `0px` overflow, compacted single-row `50px` mobile header, balanced 2×3 cohort filters, and eliminated `favicon` 404 (`0` console errors).
* [x] `COMPLETED` **(Stage 6 — Full Scientific Investigation, Ch 00–12)** Built complete Chapters `04–12`, `ClaimVerificationBadge`, archival navigation, and interactive workflows across all 5 viewports.
* [x] `COMPLETED` **(Stage 6.1 / Stage 7 — Scientific Integrity, Accessibility, Performance, SEO & Production Readiness)** Executed independent CSV statistical reproduction fixing Ch 05 `n=714` denominators/p-values, adding `1,000x` `Pclass×Sex` conditional network permutations, `6-stratum` `Embarked`/`AgeMissing`/`CabinMissing` CMH controls, manifest divisor disclosure, and non-rejection vs. MAR proof nuance; fixed Ch 04 `sex_and_class` drawer trigger and WCAG AA color contrasts; split SSR core vs. async `/data/passenger_manifest_v2.json` (`index.html` `-44%`); and shipped `/opengraph-image`, `/robots.txt`, `/sitemap.xml`, and `next.config.ts` caching/security headers.
* [x] `COMPLETED` **(Stage 8 — Independent Release Audit, Authorized Corrections & RC Readiness)** Verified immutable SHA-256 baseline (`titanic_pipeline.py`, `submission.csv`), two-run deterministic export invariance, applied authorized Ch 06 (`77.3%–100.0% per size bin; 87.1% (54/62) overall`) and Ch 12 (`2nd-class males >12 years: 6.7% (6/90)` separating `>18` `6/84`) edits, investigated nested `next@15.5.29 -> postcss@8.4.31` advisories (`0` Next 15 patches; `next@16.5.0` upgrades to `8.5.23`), hardened CSP/headers, verified `743/743` computed WCAG AA contrast + modal focus trap/restore, cold-load Core Web Vitals (`TTFB 6 ms`, `LCP 520 ms`, `CLS 0`), exact JPEG provenance dimensions, and configurable `web/vercel.json` + `.env.example` ([`reports/findings/08_stage8_release_audit_report.md`](../reports/findings/08_stage8_release_audit_report.md)).
* [x] `COMPLETED` **(Release Step 1 — Next.js 16.5.0 Migration Assessment)** Completed read-only compatibility & breaking-change audit across all `31` files in `web/` without modifying `package.json`, `titanic_pipeline.py`, `submission.csv`, or statistical exports ([`reports/findings/09_nextjs16_migration_assessment.md`](../reports/findings/09_nextjs16_migration_assessment.md)).
* [x] `COMPLETED` **(Release Step 2 — Controlled `next@16.5.0` + `eslint@9.39.5` Migration & Full Regression)** Upgraded `next` to `^16.5.0`, added `eslint@^9` + `eslint-config-next@^16.5.0` with standalone `"lint": "eslint ."` and [`web/eslint.config.mjs`](../web/eslint.config.mjs), resolved nested `postcss@8.5.23` (`0` audit vulnerabilities), hardened React 19 hooks in `ScrollReveal.tsx` / `Chapter10To12ArchiveAndVerdict.tsx`, verified Turbopack `next build`, `eslint`, `tsc`, `14/14` `pytest`, `ruff`, `mypy`, 5-viewport Chromium CSP/a11y QA, and immutable SHA-256 ML checksums.
* [x] `COMPLETED` **(Release Step 3 — Hosted Vercel Deployment & Live Smoke Verification)** Extracted `getSiteUrl` ([`web/src/lib/siteUrl.ts`](../web/src/lib/siteUrl.ts)) so metadata/sitemap/robots emit hosted Vercel origins cleanly; linked `HarshkumarG007/Titanic` (root [`web/`](../web)) to Vercel project `titanic` (`prj_Lxr6Hz1F9SLSWzcQmGEPKAOQaR53`, team `harsh-kumar-g`), built `dpl_2CvxGJhN2c9kh2NMh6wpsEimGk3T` (`READY`), and verified HTTP `200`, valid OpenGraph/robots/sitemap (`https://titanic-five-omega.vercel.app`), CSP/HSTS headers, and async manifest JSON with `ssoProtection` enabled (`noindex`).
* [x] `COMPLETED` **(Release Step 4 — Public `.vercel.app` Portfolio Release)** Configured Vercel `ssoProtection: { deploymentType: "preview" }` on `prj_Lxr6Hz1F9SLSWzcQmGEPKAOQaR53` (keeping preview deployments private without requiring a custom domain), verified unauthenticated public `HTTP 200` on [`https://titanic-five-omega.vercel.app`](https://titanic-five-omega.vercel.app) (HTML, `/robots.txt`, `/opengraph-image`, CSP/HSTS headers), and added live portfolio links to [`README.md`](../README.md) & [`docs/`](../docs). *(Optional human NVDA/VoiceOver listening check can be done directly against the live URL at any time.)*
