# System Architecture — Titanic Survival Prediction

## 1. High-Level Architecture
The project implements a **staged, batch-oriented tabular ML architecture** delivered through two self-contained entrypoints:
1. **CLI Script (`titanic_pipeline.py`):** Modular, stage-selectable Python execution engine (`1,159` lines) writing reproducible reports, charts, and submissions to `outputs/` and root `submission.csv`.
2. **Kaggle-Ready Notebook (`titanic_master_notebook.ipynb`):** Standalone, executed Jupyter notebook mirroring all four stages with inline visualizations and automatic `/kaggle/input/titanic` vs local path resolution.

3. **Deep EDA Suite (`src/eda/` & `notebooks/titanic_deep_eda.ipynb`):** Independent, zero-mutation 6-module statistical investigation & storytelling engine writing 10 PNGs (`reports/figures/`), 3 offline Plotly HTML explorers (`reports/interactive/`), 7 reports (`reports/findings/`), and the schema-versioned `Atlantic Archive` web payload (`web/src/data/atlantic_archive_v1.json`).
4. **Atlantic Archive Interactive Data Publication (`web/`):** Decoupled Next.js 15 App Router publication (`Node v22.17.0`, `Tailwind CSS 3.4`, `React 19`, custom accessible SVGs, CSS motion system) delivering Stage 6/7 Production Edition (`Chapters 00–12`, Schema `v2.1.0`): SSR-split [`atlantic_archive_core_v2.json`](../web/src/data/atlantic_archive_core_v2.json) + async [`passenger_manifest_v2.json`](../web/public/data/passenger_manifest_v2.json) (`344 KB` initial `index.html`, down `44%` from `618 KB`), dynamic `/opengraph-image`, `/robots.txt`, `/sitemap.xml`, `LOWESS it=0` (`n=714` strict observed denominators), unconditional + `Pclass×Sex` conditional ticket-network permutations (`p < 0.001`), 3-stratum & 6-stratum CMH analyses, and WCAG AA verified contrasts (`>= 4.5:1`).

> **Architecture Status Distinction:**
> * **Currently Implemented:** Production ML pipeline (`titanic_pipeline.py`, `titanic_master_notebook.ipynb`), Modular Deep EDA Suite (`src/eda/`, `notebooks/titanic_deep_eda.ipynb`, `reports/`), and **Stage 6.1 / Stage 7 Audited *Atlantic Archive* Web Publication** (`web/` Chapters `00–12`, schema `v2.1.0`, SSR-split core + async manifest, SEO/OG metadata, `next.config.ts` caching/security headers), `requirements.txt`, initialized Git repo + `.gitignore`, and automated `pytest` + `ruff` + `mypy` + `next build` + Chromium Playwright QA.
> * **Optional / Future:** Auxiliary Kaggle experiment `C6`/`C1b` submission (`reports/findings/07_error_forensics_and_new_candidates.md`) or external hosting deploy (not yet authorized).

## 2. System Components
Mapped directly to verified symbols in [`titanic_pipeline.py`](../titanic_pipeline.py):
* **`ProjectPaths` (`L122–L152`):** Immutable dataclass discovering local vs `/kaggle/input/titanic` and `/kaggle/working` directories and provisioning `outputs/eda_plots` and `outputs/model_plots`.
* **`run_baseline_stage` (`L183–L293`):** Evaluates raw-feature `LogisticRegression` and `RandomForestClassifier` inside `Pipeline` + `ColumnTransformer` under `StratifiedKFold(10)` and `RepeatedStratifiedKFold(10, 3)`; writes `outputs/submission_baseline.csv`.
* **`run_eda_stage` (`L300–L476`):** Audits schema, missingness, `Sex`/`Pclass`/`Embarked` survival rates, generates 4 PNG plots (`01`–`04`), and writes `outputs/eda_summary.md`.
* **`TitanicFeatureEngineer` (`L483–L687`):** `BaseEstimator`/`TransformerMixin` executing fold-isolated imputations, domain feature creation (`NameLen` pruned), `gate_wcb_only=True`, and Leave-One-Out smoothed `PeerWCG_Rate` with `Ticket` $\rightarrow$ `CohortKey` $\rightarrow$ `PrefixKey` fallback.
* **`build_manifest_lookup_maps` (`L690–L706`):** Extracts label-free structural booking frequencies (`TicketGroupSize`, `CohortSize`) from concatenated `train` (minus `Survived`) and `test` manifests.
* **`build_candidate_models` (`L709–L744`):** Configures 8 regularized estimators (`LogisticRegression`, `SVC`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `LightGBM`, `XGBoost`, `CatBoost(allow_writing_files=False)`).
* **`_evaluate_regime_cv` (`L747–L809`):** Runs leak-free CV for one feature representation (`add_wcg_signal=False` or `True`), collecting OOF and fold-averaged test predictions.
* **`run_advanced_pipeline_stage` (`L812–L1042`):** Runs both `StratifiedKFold(10)` and `GroupKFold(10, groups=Ticket)` across `Structural-Only All-8`, `Cohort-Aware All-8`, `Dual-Regime 50/50 Blend`, and `Routed Regime Ensemble`; selects `Routed Regime Ensemble`, exports `outputs/model_comparison.csv` + plots `05`–`06`, and saves `submission.csv` + `outputs/submission_final.csv`.
* **`run_verify_and_submit_stage` (`L1049–L1125`):** Enforces schema/ID/dtype assertions, diffs against `gender_submission.csv` and `submission_baseline.csv`, checks `kaggle` CLI / `~/.kaggle/access_token` or `kaggle.json`, and prints upload instructions.

## 3. Technology Stack
* **Runtime:** Python `3.13.5`
* **Core Libraries:** `pandas 2.3.3`, `numpy 2.2.4`, `scipy 1.15.2`, `scikit-learn 1.6.1`
* **Gradient Boosting:** `lightgbm 4.6.0`, `xgboost 3.0.5`, `catboost 1.2.8`
* **Visualization, Statistics & Network Stack:** `matplotlib 3.10.6`, `seaborn 0.13.2`, `plotly 6.3.1`, `statsmodels 0.14.5`, `shap 0.52.0`, `missingno 0.5.2`, `networkx 3.5`, `nbformat 5.10.4`, `nbconvert 7.16.6`
* **Editorial Web Application (`web/`):** `Node v22.17.0` (`npm 11.4.2`), `Next.js 15.5.29` (`App Router`), `React 19`, `TypeScript 5.8`, `Tailwind CSS 3.4` (`116 kB` static First Load JS)

## 4. Data Flow
```mermaid
flowchart LR
    A["train.csv + test.csv + gender_submission.csv"] --> B["ProjectPaths.discover()"]
    B --> C["Stage 1: Baseline Pipeline"]
    C --> C1["outputs/submission_baseline.csv"]
    B --> D["Stage 2: EDA Audit & Plotting"]
    D --> D1["outputs/eda_plots/*.png & eda_summary.md"]
    B --> E["Stage 3: build_manifest_lookup_maps() (Label-Free)"]
    E --> F["10-Fold StratifiedKFold Loop"]
    F --> G["TitanicFeatureEngineer.fit(X_tr, y_tr) -> transform()"]
    G --> H["ColumnTransformer (StandardScaler + OneHotEncoder)"]
    H --> I["8 Base Models -> OOF & Fold-Averaged Test Probs"]
    I --> J["Soft-Vote Ensemble Selection"]
    J --> K["submission.csv & outputs/model_plots/*.png"]
    K --> L["Stage 4: run_verify_and_submit_stage()"]
```

## 5. Machine Learning Pipeline & Preprocessing Architecture
* **Stage 1 Baseline Preprocessing:** `SimpleImputer(median)` + `StandardScaler` on numeric `[Age, SibSp, Parch, Fare]`; `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` on `[Pclass, Sex, Embarked]`.
* **Stage 3 Advanced Preprocessing:**
  1. `TitanicFeatureEngineer` generates `28` numeric features and `8` categorical features.
  2. `ColumnTransformer` scales all numeric features (`StandardScaler`) and one-hot encodes categoricals (`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`), fitted freshly on each training fold's transformed DataFrame.

## 6. Feature Engineering Architecture
1. **Stateless Structural Extraction (`_extract_stateless`):** Normalizes `Title` via `TITLE_MAP` (catching test-only `Dona` $\rightarrow$ `Noble`), computes `NameLen`, `HasParens`, `FamilySize`, `IsAlone`, `FamilyGroup`, `HasCabin`, `Deck`, `CabinCount`, `AgeMissing`, `IsZeroFare`, `TicketIsNumeric`, `Sex_Pclass`, `AdultMale`, and `WomanOrBoy`.
2. **Fold-Fitted Imputations (`fit` $\rightarrow$ `transform`):**
   * `Age`: Hierarchical fallback `(Title, Pclass)` median $\rightarrow$ `(Sex, Pclass)` median $\rightarrow$ global fold median.
   * `Fare`: Hierarchical fallback `(Pclass, Embarked)` median $\rightarrow$ `Pclass` median $\rightarrow$ global fold median.
   * `Embarked`: Fold mode.
3. **Derived Economic & Life-Stage Features:** `FarePerPerson = Fare / max(TicketGroupSize, 1)`, `LogFare`, `LogFarePerPerson`, `IsChild`, `IsYoungBoy`, `AgeBin`, `Age_x_Pclass`.
4. **Leave-One-Out Peer Cohort Signal (`PeerWCG_Rate`, `HasPeerWCG`):** Records `WomanOrBoy` outcome sums/counts by `Ticket` and `CohortKey` strictly from `y_train_fold`. On `.transform()`, subtracts self by `PassengerId` if present in `fit_wcb_y_by_pid_` and applies Laplace smoothing (`alpha = 2.0`) toward the fold survival prior.

## 7. Model Training, Evaluation & Prediction Workflows
* **Training:** For each of `10` stratified folds (`RANDOM_STATE=42`), all `8` base models train on the exact same preprocessed fold matrix. Test probabilities are averaged equally across all `10` fold models (`fold bagging`).
* **Evaluation:** Out-of-fold predictions (`N = 891`) are scored on `Accuracy`, `ROC-AUC`, `LogLoss`, and `F1`. Both `All-8 Diverse Soft-Vote` and `Calibrated-6 Ensemble` are compared; selection maximizes `(CV10_Accuracy, -CV10_LogLoss)`.
* **Prediction:** Threshold `>= 0.5` maps averaged ensemble test probabilities to `{0, 1}` integers in `submission.csv`.

## 8. Project Folder Structure
```text
C:\Users\Lenovo\Downloads\titanic\
├── train.csv                        # 891 labeled training rows
├── test.csv                         # 418 unlabeled test rows
├── gender_submission.csv            # Sample Kaggle submission (all-female baseline)
├── titanic_pipeline.py              # Modular 4-stage production Python script
├── titanic_master_notebook.ipynb    # Executed Kaggle-ready Jupyter notebook
├── submission.csv                   # Final ensemble submission (root output)
├── README.md                        # Project overview & quick start
├── src/
│   └── eda/                         # 6-module reusable Deep EDA, inference, web-compiler & plotting package
├── web/                             # Atlantic Archive editorial publication (Next.js App Router, Stage 5 prototype)
│   ├── public/images/               # Verified public-domain 1912 Wikimedia archival plates
│   └── src/                         # Editorial components, exact parity stats, versioned JSON data & provenance
├── notebooks/
│   └── titanic_deep_eda.ipynb       # Executed narrative-driven Deep EDA & storytelling notebook
├── reports/
│   ├── figures/                     # 10 publication PNGs (01-10)
│   ├── interactive/                 # 3 offline-bundled Plotly HTML explorers (01-03)
│   └── findings/                    # 7 Markdown synthesis, ablation & forensics reports (01-07)
├── tests/                           # 14 automated pytest verification tests (ML, EDA Stages 2-5 & TS-Python parity)
├── docs/                            # Structured Vibe Coding documentation suite
├── outputs/
│   ├── eda_summary.md               # Statistical EDA summary
│   ├── model_comparison.csv         # CV metrics table across all models
│   ├── submission_baseline.csv      # Stage 1 baseline submission
│   ├── submission_final.csv         # Stage 3 ensemble backup copy
│   ├── eda_plots/                   # 01-04 EDA figures (150 DPI)
│   └── model_plots/                 # 05-06 Model benchmark & diagnostic figures
└── requirements.txt                 # Pinned runtime & QA dependencies
```

## 9. Component Interactions & Integration Points
* **Internal:** Stage 1 passes `baseline_df` into Stage 3 so benchmark charts include `Starter Baseline LR` alongside `PRIOR_KAGGLE_SCORE = 0.76315`; Stage 4 reads `submission.csv`, `outputs/submission_baseline.csv`, and `gender_submission.csv`.
* **External:** Supports Kaggle Notebooks (`/kaggle/input/titanic`, `/kaggle/working`) and optional `kaggle` CLI integration (`~/.kaggle/kaggle.json` currently absent).

## 10. Reproducibility, Scalability & Architectural Trade-offs
* **Reproducibility:** Deterministic splits and model seeds (`RANDOM_STATE = 42`); script and notebook generate identical `submission.csv`.
* **Scalability:** Tailored for small tabular datasets (`~10^3` rows, `~30s` total runtime). If scaled to `10^6+` rows, iterating `iterrows()` in `PeerWCG_Rate` should be vectorized via `.map()` / NumPy lookups, and `SVC (RBF)` replaced with linear/tree models.
* **Key Trade-offs:**
  * *Inline Notebook vs Shared Package Import:* Duplicating core logic inside `titanic_master_notebook.ipynb` allows standalone single-file upload to Kaggle Notebooks at the cost of requiring manual or tested parity with `titanic_pipeline.py`.
  * *Manifest Ticket Counts vs Strict Inductive Serving:* Using `train + test` feature frequencies captures true ship party size for static batch evaluation, trading away out-of-the-box single-row online inference without an external ticket-size lookup store.
