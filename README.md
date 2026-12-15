# Titanic: Machine Learning from Disaster — End-to-End Solution

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset: Kaggle Titanic](https://img.shields.io/badge/Dataset-Kaggle%20Titanic-20BEFF.svg)](https://www.kaggle.com/competitions/titanic)
[![Live Exhibition: Vercel](https://img.shields.io/badge/Live%20Exhibition-Vercel-091522.svg)](https://titanic-five-omega.vercel.app)

A structured, leak-free ML workflow and interactive statistical narrative progressing from a clean starter baseline to exploratory data analysis, domain feature engineering, a generalization-verified `Routed Regime Ensemble`, automated `pytest`/`ruff`/`mypy` QA, Kaggle CLI submission (**`0.79186` Public Leaderboard**, up **`+0.02871`** from prior `0.76315`), and **[The Atlantic Archive](https://titanic-five-omega.vercel.app)** (`Ch 00–12` Next.js 16 edition).

## Workspace Deliverables

| File                                                                   | Purpose                                                                                                                |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [`titanic_pipeline.py`](titanic_pipeline.py)                           | Modular 4-stage Python script (`--stage baseline\|eda\|train\|verify\|all`)                                            |
| [`titanic_master_notebook.ipynb`](titanic_master_notebook.ipynb)       | Executed, Kaggle-ready notebook (auto-detects `/kaggle/input/titanic` vs local)                                        |
| [`submission.csv`](submission.csv)                                     | Latest validated ensemble predictions (`418` rows, `36.12%` predicted survival, **`0.79186` LB**)                      |
| [`tests/`](tests)                                                      | `pytest` ML, Deep EDA, zero-leakage & Web parity suites (`14/14` passing)                                              |
| [`src/eda/`](src/eda)                                                  | Deep EDA, statistical inference, network & Next.js archive JSON compiler (`export_web_archive.py`)                     |
| [`web/`](web)                                                          | **The Atlantic Archive** — Live Portfolio App ([`titanic-five-omega.vercel.app`](https://titanic-five-omega.vercel.app), `Ch 00–12`, `Next.js 16.5.0` Turbopack, `ESLint 9`, `0` audit CVEs, `v2.1.0`) |
| [`notebooks/titanic_deep_eda.ipynb`](notebooks/titanic_deep_eda.ipynb) | Executed publication-grade Deep EDA & narrative storytelling notebook                                                  |
| [`reports/figures/`](reports/figures)                                  | 10 Deep EDA statistical, interaction, clustering & SHAP PNGs (`01`–`10`)                                               |
| [`reports/interactive/`](reports/interactive)                          | 3 offline Plotly HTML explorers (`01`–`03`)                                                                            |
| [`reports/findings/`](reports/findings)                                | Deep EDA, ML handoff, error forensics, Stage 8 audit & Next.js 16 migration plan (`01`–`09`)                           |
| [`requirements.txt`](requirements.txt)                                 | Pinned runtime and QA dependencies (`Python 3.13.5`)                                                                   |
| [`.gitignore`](.gitignore)                                             | Git ignore policy excluding caches, `catboost_info/`, and secret files                                                 |
| [`outputs/submission_baseline.csv`](outputs/submission_baseline.csv)   | Stage 1 baseline predictions (`34.69%` predicted survival)                                                             |
| [`outputs/eda_summary.md`](outputs/eda_summary.md)                     | Statistical findings from `train.csv` and `test.csv`                                                                   |
| [`outputs/model_comparison.csv`](outputs/model_comparison.csv)         | Full Stratified 10-fold CV & unseen-ticket `GroupKFold` benchmark table                                                |
| [`outputs/eda_plots/`](outputs/eda_plots)                              | 4 publication-ready EDA figures (`01`–`04`)                                                                            |
| [`outputs/model_plots/`](outputs/model_plots)                          | Dual-regime benchmark progression, feature importances, ROC & confusion matrix (`05`–`06`)                             |
| [`docs/`](docs)                                                        | Complete 12-file engineering documentation suite                                                                       |
| [`LICENSE`](LICENSE)                                                   | MIT License covering original repository code, notebooks, and web application                                          |

---

## Verified Progression (Local CV & Kaggle Public Leaderboard)

| Stage / Submission                                                                   | 10-Fold Strat Acc               | `GroupKFold(Ticket)` Acc | ROC-AUC      | LogLoss                     | Kaggle Public LB      |
| ------------------------------------------------------------------------------------ | ------------------------------- | ------------------------ | ------------ | --------------------------- | --------------------- |
| Prior Baseline (`ref: 49806120`)                                                     | —                               | —                        | —            | —                           | `0.76315`             |
| Stage 1: Baseline `LogisticRegression`                                               | `0.8024`                        | —                        | `0.8519`     | `0.4481`                    | —                     |
| Stage 1: Baseline `RandomForest (depth=5)`                                           | `0.8305`                        | —                        | `0.8647`     | `0.4121`                    | —                     |
| Stage 3: `Structural-Only All-8`                                                     | `0.8384`                        | `0.8272`                 | `0.8777`     | `0.3883`                    | —                     |
| Stage 3: `Dual-Regime 50/50 Blend` (`ref: 59457229`)                                 | `0.8541`                        | `0.8339`                 | `0.8884`     | `0.3709`                    | `0.77990`             |
| Stage 3: `Cohort-Aware All-8`                                                        | `0.8586`                        | `0.8350`                 | `0.8945`     | `0.3606`                    | `0.78468` _(initial)_ |
| **Final Champion: `Routed Regime Ensemble + TicketPrefixKey` (`ref: 59457892`)**     | **`0.8586`** _(3×10: `0.8575`)_ | `0.8272`                 | `0.8947`     | `0.3595` _(3×10: `0.3583`)_ | **`0.79186`**         |
| Phase 17 Auxiliary Experiment: `H4 Core-6 Pruned+EDA Interactions` (`ref: 59459112`) | `0.8563` _(3×10: `0.8541`)_     | `0.8418` _(SGKF)_        | **`0.8977`** | **`0.3572`**                | `0.78947`             |
| Phase 18 Auxiliary Experiment: `C6 Top-6 w/ RF + Forensic Slices` (`ref: 59908250`) | `0.8620` _(Rep0; 3×10: `0.8519`)_ | `0.8451` _(SGKF)_        | `0.8945`     | `0.3577` _(3×10)_           | `0.78468`             |

---

## Deep EDA & Phase 17 Ablation Highlights

- **Non-Linear `Age` & Boy Priority:** Global `Age` appears null (`Mann-Whitney p = 0.1605`), yet stratifying reveals **Class 2 boys (`<=12`)** survived at **`100.0%` (`n=9`)** vs. **`6.7%` (`n=90`)** for older Class-2 males. Apparent lower young-girl survival (`59.4%`) is a **Class-3 composition effect** (`23/32` girls `<=12` in Steerage).
- **Resolved Class-3 `FarePerPerson` Q4 Inversion:** Highest Class-3 per-person fares (`Q4` median `£8.05`, `15.0%` survival) underperform lowest `Q1` (`£5.30`, `28.5%` survival) because **`67.5%` of `Q4` were solo adult males** paying single full steerage berths vs. **`83.7%` shared family/group tickets** in `Q1`.
- **Missingness & Network Dependence:** `Age` missingness (`136/177` in Class 3) across 6 `Pclass×Sex` strata is **statistically compatible with conditional MAR** (`CMH OR = 0.931, p = 0.753`, noting low cell power such as `n=11` in Class 2), whereas `Cabin` retains sharp within-class selection (`CMH OR = 0.398, p = 0.0039`; Class 1 `p = 0.0299`, Class 2 `p = 0.0071`). Shared-ticket groups exhibit **`63.4%` unanimous survival** across `134` groups, above both `42.8%` (`43.1%`) unconditional and **`46.0%` `Pclass×Sex`-stratified permutation nulls** (`p < 0.001`, `assortativity = 0.5075`).
- **Controlled Ablations & Forensics ([`06`](reports/findings/06_ml_handoff_ablation_benchmark.md), [`07`](reports/findings/07_error_forensics_and_new_candidates.md)):** Pruning VIF singularities + explicit EDA interactions lifted `LogisticRegression` `+0.0079` (`0.8245` $\rightarrow$ `0.8324`) and boosted `H4 Core-6` AUC (`0.8977`) / LogLoss (`0.3572`). Submitting `H4 Core-6` (`outputs/submission_h4_core6.csv`, `ref: 59459112` $\rightarrow$ **`0.78947`**), testing **`C6`** (`outputs/submission_c6.csv`, `ref: 59908250` $\rightarrow$ **`0.78468`**), and verifying `C1b` (`outputs/submission_c1b_30f.csv` $\rightarrow$ `0` row diffs vs. champion) empirically proved `All-8 + TicketPrefixKey` (`0.79186` in `submission.csv`) remains strongest.
- **_The Atlantic Archive_ Web Investigation ([`web/`](web), Audit [`08`](reports/findings/08_stage8_release_audit_report.md) & [`09`](reports/findings/09_nextjs16_migration_assessment.md)):** Decouples SciPy/statsmodels computation (`v2.1.0`, strict `891` train vs. `418` `Outcome Unknown` separation) from a `Next.js 16.5.0` (Turbopack + `ESLint 9`) `12`-chapter interactive publication (`0` npm audit advisories via `postcss@8.5.23`, `723/723` visible WCAG AA contrast pass, WAI-ARIA `tablist`/focus-trapped modal, CSP/HSTS headers) — deployed live at **[`titanic-five-omega.vercel.app`](https://titanic-five-omega.vercel.app)** (`ssoProtection` scoped to preview branches only).

---

## Quick Start & QA

```powershell
python -u titanic_pipeline.py                          # Run ML production pipeline end-to-end
python -m pytest -v                                    # Run full ML, Deep EDA & Web parity suite (14/14 passing)
python -m ruff check src/ tests/ titanic_pipeline.py   # Lint check (0 issues)
python -m mypy src/eda/ titanic_pipeline.py --ignore-missing-imports  # Type check (0 issues)
npm --prefix web run lint                              # Standalone ESLint 9 + Next.js 16 check
npm --prefix web run typecheck                         # TypeScript strict check
npm --prefix web run build                             # Build Atlantic Archive (Next.js 16.5.0 Turbopack)
npm --prefix web run start                             # Launch live local exhibition on http://localhost:3000
python -m kaggle competitions submissions -c titanic   # Inspect Kaggle submission scores
```

---

## Engineering Documentation (`docs/`)

| Document                                       | Focus                                                          |
| ---------------------------------------------- | -------------------------------------------------------------- |
| [`docs/PRD.md`](docs/PRD.md)                   | Objectives, requirements, success metrics & constraints        |
| [`docs/architecture.md`](docs/architecture.md) | System components, data flow, preprocessing & trade-offs       |
| [`docs/rules.md`](docs/rules.md)               | Coding, leakage prevention, reproducibility & Git standards    |
| [`docs/design.md`](docs/design.md)             | Visualization palette, chart layout & notebook/CLI formatting  |
| [`docs/task.md`](docs/task.md)                 | Phases `1–19` sequential development roadmap                   |
| [`docs/memory.md`](docs/memory.md)             | Persistent project status, resolved bugs & metrics ledger      |
| [`docs/data_card.md`](docs/data_card.md)       | Dataset schema, missingness, duplicates (`0`) & edge cases     |
| [`docs/decisions.md`](docs/decisions.md)       | Architectural Decision Records (`ADR-001`–`ADR-008`)           |
| [`docs/deployment.md`](docs/deployment.md)     | Runtime config, Kaggle CLI workflow & submission history       |
| [`docs/methodology.md`](docs/methodology.md)   | Feature ablations, regularization & CV evaluation strategy     |
| [`docs/security.md`](docs/security.md)         | Competition compliance, secrets & dependency posture           |
| [`docs/testing.md`](docs/testing.md)           | `pytest`, `ruff`, `mypy` & script/notebook parity verification |

---

## Dataset Attribution, Provenance & License

### Original Kaggle Dataset & Creator Credits

All tabular survival records (`train.csv`, `test.csv`, `gender_submission.csv`) originate from the canonical Kaggle competition:

- **Competition & Dataset:** [**Titanic - Machine Learning from Disaster**](https://www.kaggle.com/competitions/titanic) ([Direct Data Files](https://www.kaggle.com/competitions/titanic/data))
- **Competition Author / Host:** **Will Cukierski** (2012), hosted on **Kaggle**
- **Upstream Statistical Curation (`titanic3`):** Adapted from the `titanic3` benchmark compiled and cleaned by **Thomas Cason** (University of Virginia) and maintained by **Prof. Frank E. Harrell Jr.** ([Vanderbilt University Department of Biostatistics](https://hbiostat.org/data/), `Hmisc`/`rms` packages), building on historical passenger scholarship from _Encyclopedia Titanica_ and Michael A. Findlay's passenger compilation in Eaton & Haas (_Titanic: Triumph and Tragedy_, 1994).

**Official Kaggle Citation:**

```bibtex
@misc{titanic,
  author = {Will Cukierski},
  title = {Titanic - Machine Learning from Disaster},
  publisher = {Kaggle},
  year = {2012},
  url = {https://www.kaggle.com/competitions/titanic}
}
```

### License Boundaries (Code vs. Data vs. Archival Media)

| Component                                                                                                      | License / Governance                                                        | Notes                                                                                                                            |
| -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **Original Source Code, Notebooks, Docs & Web App** (`titanic_pipeline.py`, `src/`, `tests/`, `web/`, `docs/`) | [**MIT License**](LICENSE)                                                  | Copyright (c) 2026 Harshkumar (`HarshkumarG007`)                                                                                 |
| **Competition Datasets** (`train.csv`, `test.csv`, `gender_submission.csv`)                                    | [**Kaggle Terms of Use & Competition Rules**](https://www.kaggle.com/terms) | Provided for competition, educational, and non-commercial research use; excluded from the repository MIT grant                   |
| **Archival Photographs** (`web/public/images/`)                                                                | **Public Domain** (`PD-old` / `PD-1923`)                                    | Sourced via Wikimedia Commons; see full provenance in [`web/src/data/image_provenance.json`](web/src/data/image_provenance.json) |
