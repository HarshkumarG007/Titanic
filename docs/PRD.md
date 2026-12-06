# Product Requirements Document (PRD) — Titanic Survival Prediction

## 1. Project Overview
The **Titanic Survival Prediction** project (`C:\Users\Lenovo\Downloads\titanic`) builds a clean, reproducible, end-to-end tabular machine learning pipeline for the Kaggle **Titanic - Machine Learning from Disaster** competition. It bridges beginner clarity and production ML rigor through a structured four-stage workflow:
1. Clean Starter Baseline (`Stage 1`)
2. Exploratory Data Analysis (`Stage 2`)
3. Domain Feature Engineering & Diverse Ensembling (`Stage 3`)
4. Automated Submission Validation & Kaggle Upload Readiness (`Stage 4`)

## 2. Problem Statement
Historical baseline submissions (such as the account's previous submission scoring **`0.76315`** and Kaggle's `gender_submission.csv` heuristic) rely solely on coarse rules or minimal raw features. Naive models miss non-linear survival dynamics (`Sex × Pclass`, young boys with title `Master`, true per-person ticket fare, family size extremes, and peer cohort outcomes) or suffer from preprocessing leakage and high variance on a small `891`-row training dataset.

## 3. Project Objectives
* **Beat Historical Benchmark:** Reliably exceed the prior **`0.76315`** Kaggle submission score using honest, zero-leakage cross-validation.
* **Dual Delivery Format:** Maintain both a modular CLI Python script ([`titanic_pipeline.py`](../titanic_pipeline.py)) and a self-contained Kaggle-compatible Jupyter Notebook ([`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb)).
* **Explainability & Accessibility:** Document every ML engineering step clearly enough for a non-specialist to understand while upholding staff-level engineering standards.
* **Strict Reproducibility & Validation:** Guarantee deterministic predictions and automated schema validation prior to Kaggle submission.

## 4. Business & Technical Goals
* **Technical Goal 1:** Eliminate train-to-validation target leakage across imputation, scaling, encoding, and peer survival statistics.
* **Technical Goal 2:** Combine diverse model families (linear, kernel, bagged trees, gradient boosting) to lower variance and improve probability calibration (`LogLoss` and `ROC-AUC`), not just accuracy.
* **Technical Goal 3:** Automate visual diagnostics, comparison reporting, and pre-flight submission checks so every run produces auditable artifacts.

## 5. Target Users
1. **Project Owner / Kaggle Competitor (`fkutoo`):** Needs reliable local iteration, high-scoring validated `submission.csv` output, and one-click upload compatibility with Kaggle Notebooks.
2. **ML Reviewers / Learners:** Need readable explanations of *why* baseline, EDA, feature engineering, ensembling, and submission checks are separated and sequenced.

## 6. User Requirements
* Run the entire four-stage workflow locally with one command (`python titanic_pipeline.py`) or stage-by-stage (`--stage`).
* Run the exact same logic inside Kaggle Notebooks without manual path changes.
* Inspect plain-English insights paired with quantitative CV tables and publication-grade charts.
* Obtain a validated `submission.csv` ready for direct Kaggle upload.

## 7. Functional Requirements
* **FR-1 (Baseline Benchmarking):** Evaluate simple raw-feature `LogisticRegression` and `RandomForest` baselines via stratified CV and write `outputs/submission_baseline.csv`.
* **FR-2 (EDA Reporting):** Compute dataset dimensions, missingness audits, survival breakdowns, and export 4 diagnostic PNGs plus `outputs/eda_summary.md`.
* **FR-3 (Leak-Free Feature Engineering):** Extract `Title`, group-imputed `Age`, `FarePerPerson`, `FamilyGroup`, `Deck`, `TicketGroupSize`, `CohortSize`, and Leave-One-Out `PeerWCG_Rate` strictly inside CV folds.
* **FR-4 (Multi-Model Training & Ensembling):** Train 8 candidate models (`LogisticRegression`, `SVC`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `LightGBM`, `XGBoost`, `CatBoost`), benchmark CV metrics to `outputs/model_comparison.csv`, and generate `submission.csv` via the selected soft-voting ensemble.
* **FR-5 (Pre-Flight Validation):** Assert row count (`418`), column schema (`PassengerId,Survived`), ID alignment (`892–1309`), zero nulls, binary integers `{0, 1}`, and survival-rate sanity checks.

## 8. Non-Functional Requirements
* **Reproducibility:** Fixed `RANDOM_STATE = 42` across splits and estimators; identical `submission.csv` between Python script and notebook.
* **Runtime Efficiency:** Complete end-to-end script execution in under `60` seconds on local CPU (observed `27s`).
* **Portability:** Graceful degradation if optional gradient-boosting packages (`lightgbm`, `xgboost`, `catboost`) are absent; automatic path discovery between local workspace and `/kaggle/input/titanic`.
* **Compliance:** Strictly obey Kaggle competition rules (zero hand-labeling, zero external ground-truth lookup).

## 9. MVP Scope
* **In Scope (Delivered):** Local Python pipeline (`titanic_pipeline.py`), executed Kaggle notebook (`titanic_master_notebook.ipynb`), EDA & model plots, comparison tables, validated `submission.csv`, and `docs/` engineering documentation.
* **Out of Scope (Current Phase):** Web UI / REST API serving, real-time streaming inference, external historical passenger datasets, or automated Kaggle API uploads without user-supplied credentials.

## 10. Features & Priorities
| Priority | Feature / Capability | Status |
| --- | --- | --- |
| P0 | Leak-free CV harness & starter baseline | Implemented |
| P0 | Multi-model ensemble & validated `submission.csv` | Implemented |
| P0 | Comprehensive `docs/` engineering documentation | Implemented (Synchronized Phases 1–16) |
| P1 | Automated EDA report & diagnostic visualizations | Implemented (`outputs/` + Deep EDA Suite in `src/eda/` & `reports/`) |
| P1 | Automated `pytest` unit, leakage & regression suite | Implemented (`12/12` tests passing across ML + EDA) |
| P2 | Dependency pinning (`requirements.txt`) & Git hygiene (`.gitignore`) | Implemented |
| P2 | Direct Kaggle CLI submission integration (requires user token) | Implemented (`ref: 59457892`, `0.79186` Public LB) |

## 11. Success Metrics
* **Primary Competition Metric:** 10-fold OOF Classification Accuracy $> 0.84$ (currently **`0.8586`** [`Routed Regime Ensemble + TicketPrefixKey`], `0.79186` Kaggle Public LB, beating prior `0.76315` by `+0.02871`).
* **Calibration & Ranking Metrics:** OOF `ROC-AUC` $\ge 0.89$ (currently **`0.8947`**) and `LogLoss` $< 0.38$ (currently **`0.3595`**; `3×10` `0.3583`).
* **Submission Sanity:** Predicted test survival rate aligned near the `38.38%` training base rate (`36.12%` in latest verified `submission.csv`).

## 12. Constraints
* Kaggle Titanic rules: max `10` submissions/day, max team size `10`, no private code sharing outside teams, no hand-labeling.
* Small sample size (`891` training rows, `418` test rows) strictly limits model complexity before overfitting occurs.
* Local sandbox has no `kaggle` CLI or `~/.kaggle/kaggle.json` credentials configured.

## 13. Assumptions
* `train.csv`, `test.csv`, and `gender_submission.csv` remain unmodified in the project root (or `/kaggle/input/titanic` on Kaggle).
* Batch evaluation over the passenger manifest (`train + test` non-label columns) is acceptable for computing structural `TicketGroupSize` and `CohortSize`.

## 14. Risks
* **Small-Dataset Variance:** A `418`-row test set (divided into public/private splits) can exhibit $\pm 1.5\text{--}3\%$ leaderboard variance relative to CV.
* **Script vs. Notebook Drift:** Maintaining parallel `.py` and `.ipynb` implementations without a shared import or automated parity test risks divergence over time.
* **Transductive Feature Coupling:** `TicketGroupSize` and `CohortSize` assume full manifest availability and would require adaptation for single-passenger online inference.

## 15. Future Improvements
* Suppress `catboost_info/` directory creation (`allow_writing_files=False`).
* Add `pytest` suite covering LOO leakage proofs, schema invariants, and script/notebook prediction parity.
* Log actual Kaggle public leaderboard feedback against CV after uploading `submission.csv`.
