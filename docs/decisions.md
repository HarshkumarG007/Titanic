# Architectural Decision Records (ADRs) — Titanic Survival Prediction

---

### ADR-001: Fold-Isolated Feature Transformer with Leave-One-Out `PeerWCG_Rate`
* **Date:** 2026-12-07
* **Context:** Naive baseline models scored `0.8024`–`0.8305` on 10-fold CV, missing strong survival correlations among women and children sharing a booking or family cohort.
* **Problem:** Computing group survival statistics globally before splitting leaks validation labels into training folds, while naive `fit`-time target encoding causes tree models to overfit training rows that share a group.
* **Alternatives Considered:**
  1. Pure structural features only (`add_wcg_signal=False`), achieving `0.8399` 3×10-fold CV (`Blend_Top5`) and `0.8780`–`0.8800` AUC.
  2. Unsmoothed `fit`-fold group mean target encoding without Leave-One-Out subtraction.
  3. Custom sklearn `TitanicFeatureEngineer` learning medians/modes in `.fit()` and computing `PeerWCG_Rate` using Leave-One-Out `PassengerId` subtraction with Laplace smoothing (`alpha = 2.0`).
* **Selected Approach:** Option 3 (`TitanicFeatureEngineer` with `add_wcg_signal=True`, `smoothing_alpha=2.0`).
* **Reasoning:** Empirically lifted 3×10-fold repeated CV across every model family (`LogisticRegression`: `0.8230` $\rightarrow$ `0.8406`, `LogLoss`: `0.4052` $\rightarrow$ `0.3724`; `GradientBoosting`: `0.8403` $\rightarrow$ `0.8500`; `Blend`: `0.8399` $\rightarrow$ `0.8500`, `AUC`: `0.8983`, `LogLoss`: `0.3632`) with zero self-leakage.
* **Consequences:** Requires `PassengerId` to be passed through `.transform()` and restricts `PeerWCG_Rate` from seeing validation/test target labels.
* **Current Status:** Implemented and active in [`titanic_pipeline.py`](../titanic_pipeline.py) and [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb).

---

### ADR-002: Label-Free Manifest Booking Frequencies (`TicketGroupSize` & `CohortSize`)
* **Date:** 2026-12-07
* **Context:** In `train.csv` and `test.csv`, `Fare` represents total ticket cost for all passengers sharing a `Ticket` number, and families/nannies can span the train/test split.
* **Problem:** Counting `Ticket` occurrences only inside a single training fold undercounts groups split across train/val/test, distorting `FarePerPerson = Fare / TicketGroupSize`.
* **Alternatives Considered:**
  1. Count `Ticket` frequency strictly within each training fold only.
  2. Compute label-free structural booking counts (`build_manifest_lookup_maps`) across concatenated `train` (excluding `Survived`) and `test` manifests.
* **Selected Approach:** Option 2 for batch Titanic evaluation.
* **Reasoning:** Uses zero target (`Survived`) labels and accurately reconstructs physical ship party sizes for `FarePerPerson`.
* **Consequences:** Assumes batch manifest availability; an online single-row API deployment would require persisting a precomputed ticket-count dictionary or computing counts per booking batch.
* **Current Status:** Implemented and documented in `docs/architecture.md` and `docs/data_card.md`.

---

### ADR-003: Equal-Weight Soft-Voting Across 8 Complementary Model Families
* **Date:** 2026-12-07
* **Context:** With `891` training rows, optimizing ensemble blend weights via meta-search or stacking on small OOF splits risks overfitting blend coefficients.
* **Problem:** Select a robust ensemble strategy that balances accuracy, ROC-AUC, and probability calibration (`LogLoss`) without brittle decimal weights.
* **Alternatives Considered:**
  1. Single top tree model (`GradientBoosting`, `0.8530` Acc, `0.3678` LogLoss).
  2. Nested `StackingClassifier(cv=5)` meta-learner (observed >300s runtime under repeated CV).
  3. Equal-weight probability averaging across 8 diverse model families (`All-8 Diverse Soft-Vote`) compared against a 6-model calibrated subset (`Calibrated-6 Ensemble`).
* **Selected Approach:** Option 3 (`All-8 Diverse Soft-Vote` selected automatically by `(CV10_Accuracy, -CV10_LogLoss)`).
* **Reasoning:** Zero tuned blend hyperparameters to overfit, combines linear (`LogisticRegression`), kernel (`SVC`), bagging (`RandomForest`, `ExtraTrees`), and 4 boosting frameworks (`GradientBoosting`, `LightGBM`, `XGBoost`, `CatBoost`), runs in `~27s`, and achieves `0.8507` Acc, `0.8946` AUC, and `0.3653` LogLoss.
* **Consequences:** Includes `SVC` Platt-scaled probabilities in the average; `Calibrated-6 Ensemble` remains evaluated side-by-side for visibility (`0.3638` LogLoss).
* **Current Status:** Implemented and verified.

---

### ADR-004: Dual Standalone Delivery (`.py` Script + Self-Contained `.ipynb` Notebook)
* **Date:** 2026-12-07
* **Context:** User requested both a runnable local Python script and a Kaggle-ready Jupyter notebook.
* **Problem:** Kaggle Notebooks run standalone in `/kaggle/working` without local workspace Python imports unless packaged as an attached utility script.
* **Alternatives Considered:**
  1. Single Python package imported by a thin notebook wrapper (breaks one-file upload on Kaggle).
  2. Self-contained [`titanic_pipeline.py`](../titanic_pipeline.py) and standalone [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb) sharing identical logic and seeds (`ProjectPaths` auto-detects `/kaggle/input/titanic`).
* **Selected Approach:** Option 2.
* **Reasoning:** Enables one-click Kaggle Notebook execution while preserving CLI modularity locally (`--stage`). Verified deterministic equality (`submission.csv` == `outputs/submission_final.csv`).
* **Consequences:** Introduces deliberate code duplication that must be guarded by parity checks (planned in `docs/task.md` Phases 11–12).
* **Current Status:** Implemented and verified (`nbconvert` executed cleanly).

---

### ADR-005: Stage-Gated Structured Documentation (`docs/`) Workflow
* **Date:** 2026-12-07
* **Context:** Project started with `README.md` and `outputs/eda_summary.md` but lacked formal architecture, data card, rules, testing, and roadmap tracking; prompt also surfaced a scope mismatch (`titanic` vs `playground-series-s6e11`).
* **Problem:** Prevent unverified assumptions, silent scope drift, and unreviewed changes.
* **Alternatives Considered:** Informal ad-hoc updates vs dedicated 12-document `docs/` framework with one-task-at-a-time execution gates.
* **Selected Approach:** 12-document `docs/` framework strictly scoped to **Titanic** (`C:\Users\Lenovo\Downloads\titanic`) per user confirmation.
* **Reasoning:** Establishes traceable engineering decisions, persistent context (`memory.md`), and explicit verification gates.
* **Consequences:** Every meaningful future code/test change requires updating `docs/task.md`, `docs/memory.md`, and relevant docs.
* **Current Status:** Approved by user and completed.

---

### ADR-006: Feature Pruning (`NameLen`), Adult-Male WCG Gating (`gate_wcb_only=True`), `TicketPrefixKey` Matching & `Routed Regime Ensemble`
* **Date:** 2026-12-07
* **Context:** Initial `All-8 Diverse Soft-Vote` (`Cohort-Aware`) scored `0.8507` 10-fold CV and `0.78468` Kaggle Public LB, while `GroupKFold(Ticket)` revealed degradation (`0.8171`, `LL=0.4220`) when solo/unseen-ticket passengers and adult males received noisy `NameLen` and cross-gender `PeerWCG_Rate` signals. Testing a `50/50 Dual Blend` improved `GroupKFold` (`0.8316`), but diluted connected families (`Boulos`, `Danbom`, `Johnston`, `Rosblom`, `Asplund`) and scored `0.77990` LB.
* **Problem:** Preserve `92%+` cohort accuracy for connected women/children without polluting adult men (`AdultMale`) or solo travelers, and capture families sharing sequential ticket prefixes.
* **Alternatives Considered:**
  1. `50/50 Dual Blend` (`0.77990` Public LB — diluted connected families).
  2. `Cohort-Aware All-8` (`gate_wcb_only=False` — bled wife/child survival onto adult husbands like `Compton, Mr.`).
  3. **`Routed Regime Ensemble`** with `NameLen` dropped, `gate_wcb_only=True`, and `TicketPrefixKey` (`Pclass + Ticket[:-1] + Fare.round(1)`) fallback with self-exclusion prior to group selection.
* **Selected Approach:** Option 3 (`Routed Regime Ensemble + TicketPrefixKey`).
* **Reasoning:** Connects `+12` additional `WomanOrBoy` test passengers (`89/418` total), routes `HasPeerWCG == 1` (`WomanOrBoy`) to `Cohort-Aware All-8` and all others (`HasPeerWCG == 0`) to `Structural-Only All-8`, lifts `3×10` CV to **`0.8575`** (`LL=0.3583`), `10-fold` CV to **`0.8586`** (`LL=0.3595`), `GroupKFold` to **`0.8272`**, and achieved **`0.79186`** on Kaggle Public LB (`ref: 59457892`).
* **Consequences:** Trains both `Structural-Only` and `Cohort-Aware` fold ensembles (`~65s` total runtime) and routes inference deterministically by `HasPeerWCG`.
* **Current Status:** Implemented, tested (`pytest`, `ruff`, `mypy`), and verified on Kaggle Public LB (`0.79186`).

---

### ADR-007: Isolated Six-Stage Deep EDA Suite (`src/eda/`), `LOWESS(it=0)` Smoothing & Offline Plotly Packaging
* **Date:** 2026-12-07
* **Context:** Following deployment of the production ML pipeline, an exhaustive 15-phase statistical investigation was authorized without risking regressions to [`titanic_pipeline.py`](../titanic_pipeline.py) or `submission.csv`.
* **Decisions Made:**
  1. **Namespace Isolation (`src/eda/` & `reports/`):** Kept production ML files untouched while organizing Deep EDA into 4 cohesive Python modules (`data_quality.py`, `relationship_analysis.py`, `multivariate_discovery.py`, `interactive_and_story.py`), 1 narrative notebook ([`notebooks/titanic_deep_eda.ipynb`](../notebooks/titanic_deep_eda.ipynb)), and dedicated `reports/{figures,interactive,findings}/` outputs.
  2. **Robust Binary Smoothing (`LOWESS it=0`):** Standard `statsmodels.lowess(..., it=3)` zero-weighted binary `0/1` curves on male/skewed subgroups to flat `0.0`; switching to `it=0` restored unbiased survival trends across continuous `Age`.
  3. **Honest Imputation Transparency & Offline Interactive HTMLs:** Defaulted interactive scatter exploration to observed Ages (`n=714`) with explicit dropdown overlay for `177` `Pclass × Sex` medians, and compiled all 3 Plotly HTMLs with `include_plotlyjs=True` so local `file://` inspection works offline.
* **Current Status:** Implemented, verified (`12/12` `pytest`, `ruff` 0, `mypy` 0, `nbconvert` clean), and summarized in [`reports/findings/05_eda_conclusions_and_ml_handoff.md`](../reports/findings/05_eda_conclusions_and_ml_handoff.md).

---

### ADR-008: Decoupled Python JSON Compiler + Custom Lightweight Next.js *Atlantic Archive* Publication (`web/`)
* **Date:** 2026-12-07
* **Context:** Transforming the validated Titanic EDA investigation into an interactive, editorial digital exhibition ("Titanic: Beyond the Numbers") required rich typography (`Cormorant Garamond`, `Inter`, `IBM Plex Mono`), alternating `#091522` Midnight Navy and `#F4EFE5` Warm Ivory pacing, verified 1912 archival imagery, sub-100ms interactive subgroup filtering, and strict mathematical fidelity without deploying a separate Python microservice.
* **Alternatives Considered:**
  1. Pure `Streamlit` (`1.64.0`) app: constrained by server reruns, boxed iframes, and generic analytics styling.
  2. Next.js + live `FastAPI` microservice: unnecessary backend ops, CORS, and cold-start overhead for static `n=891` training observations.
  3. **Decoupled Python Compiler (`src/eda/export_web_archive.py` $\rightarrow$ `atlantic_archive_core_v2.json` + async `/data/passenger_manifest_v2.json`) + Minimal Next.js App Router Frontend (`web/`):** Precomputes authoritative `scipy`/`statsmodels` data summaries and curated presets in Python; pairs custom accessible `<svg>` charts & pure CSS (`cubic-bezier(0.16, 1, 0.3, 1)`, reduced-motion aware) instead of heavyweight `framer-motion` or `plotly.js`; enforces exact client-side subgroup filtering parity via unit-tested log-factorial two-sided Fisher exact and Wilson score routines (`tests/test_web_archive_contract.py` proving exact parity in Node.js).
* **Selected Approach:** Option 3 (`Next.js 16.5.0 (Turbopack)` + `ESLint 9.39.5`, schema `v2.1.0`, `0` npm audit advisories via `postcss@8.5.23`).
* **Current Status:** Controlled Next.js `16.5.0` + ESLint `9` migration verified (`Ch 00–12`, `0` lint/type/audit/CSP/contrast issues across 5 Chromium viewports); awaiting manual NVDA/VoiceOver assistive walkthrough before public Vercel release.
