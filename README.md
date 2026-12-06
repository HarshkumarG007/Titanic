# Titanic: Machine Learning from Disaster — End-to-End Solution

A structured, leak-free ML workflow progressing from a clean starter baseline to exploratory data analysis, domain feature engineering, a generalization-verified `Routed Regime Ensemble`, automated `pytest`/`ruff`/`mypy` QA, and Kaggle CLI submission (**`0.79186` Public Leaderboard**, up **`+0.02871`** from prior `0.76315`).

## Workspace Deliverables

| File | Purpose |
| --- | --- |
| [`titanic_pipeline.py`](titanic_pipeline.py) | Modular 4-stage Python script (`--stage baseline\|eda\|train\|verify\|all`) |
| [`titanic_master_notebook.ipynb`](titanic_master_notebook.ipynb) | Executed, Kaggle-ready notebook (auto-detects `/kaggle/input/titanic` vs local) |
| [`submission.csv`](submission.csv) | Latest validated ensemble predictions (`418` rows, `36.12%` predicted survival, **`0.79186` LB**) |
| [`tests/`](tests) | `pytest` ML + Deep EDA unit, zero-leakage, and report verification suites (`12/12` passing) |
| [`src/eda/`](src/eda) | 4-module Deep EDA, statistical inference, network & interactive Plotly engine |
| [`notebooks/titanic_deep_eda.ipynb`](notebooks/titanic_deep_eda.ipynb) | Executed publication-grade Deep EDA & narrative storytelling notebook |
| [`reports/figures/`](reports/figures) | 10 Deep EDA statistical, interaction, clustering & SHAP PNGs (`01`–`10`) |
| [`reports/interactive/`](reports/interactive) | 3 offline Plotly HTML explorers (`01`–`03`) |
| [`reports/findings/`](reports/findings) | 5 Deep EDA statistical & evidence-classified ML handoff reports (`01`–`05`) |
| [`requirements.txt`](requirements.txt) | Pinned runtime and QA dependencies (`Python 3.13.5`) |
| [`.gitignore`](.gitignore) | Git ignore policy excluding caches, `catboost_info/`, and secret files |
| [`outputs/submission_baseline.csv`](outputs/submission_baseline.csv) | Stage 1 baseline predictions (`34.69%` predicted survival) |
| [`outputs/eda_summary.md`](outputs/eda_summary.md) | Statistical findings from `train.csv` and `test.csv` |
| [`outputs/model_comparison.csv`](outputs/model_comparison.csv) | Full Stratified 10-fold CV & unseen-ticket `GroupKFold` benchmark table |
| [`outputs/eda_plots/`](outputs/eda_plots) | 4 publication-ready EDA figures (`01`–`04`) |
| [`outputs/model_plots/`](outputs/model_plots) | Dual-regime benchmark progression, feature importances, ROC & confusion matrix (`05`–`06`) |
| [`docs/`](docs) | Complete 12-file engineering documentation suite |

---

## Verified Progression (Local CV & Kaggle Public Leaderboard)

| Stage / Submission | 10-Fold Strat Acc | `GroupKFold(Ticket)` Acc | ROC-AUC | LogLoss | Kaggle Public LB |
| --- | --- | --- | --- | --- | --- |
| Prior Baseline (`ref: 49806120`) | — | — | — | — | `0.76315` |
| Stage 1: Baseline `LogisticRegression` | `0.8024` | — | `0.8519` | `0.4481` | — |
| Stage 1: Baseline `RandomForest (depth=5)` | `0.8305` | — | `0.8647` | `0.4121` | — |
| Stage 3: `Structural-Only All-8` | `0.8384` | `0.8272` | `0.8777` | `0.3883` | — |
| Stage 3: `Dual-Regime 50/50 Blend` (`ref: 59457229`) | `0.8541` | `0.8339` | `0.8884` | `0.3709` | `0.77990` |
| Stage 3: `Cohort-Aware All-8` | `0.8586` | `0.8350` | `0.8945` | `0.3606` | `0.78468` *(initial)* |
| **Final Champion: `Routed Regime Ensemble + TicketPrefixKey` (`ref: 59457892`)** | **`0.8586`** *(3×10: `0.8575`)* | `0.8272` | `0.8947` | `0.3595` *(3×10: `0.3583`)* | **`0.79186`** |
| Phase 17 Auxiliary Experiment: `H4 Core-6 Pruned+EDA Interactions` (`ref: 59459112`) | `0.8563` *(3×10: `0.8541`)* | `0.8418` *(SGKF)* | **`0.8977`** | **`0.3572`** | `0.78947` |

---

## Deep EDA & Phase 17 Ablation Highlights

- **Non-Linear `Age` & Boy Priority:** Global `Age` appears null (`Mann-Whitney p = 0.1605`), yet stratifying reveals **Class 2 boys (`<=12`)** survived at **`100.0%` (`n=9`)** vs. **`6.7%` (`n=90`)** for older Class-2 males. Apparent lower young-girl survival (`59.4%`) is a **Class-3 composition effect** (`23/32` girls `<=12` in Steerage).
- **Resolved Class-3 `FarePerPerson` Q4 Inversion:** Highest Class-3 per-person fares (`Q4` median `£8.05`, `15.0%` survival) underperform lowest `Q1` (`£5.30`, `28.5%` survival) because **`67.5%` of `Q4` were solo adult males** paying single full steerage berths vs. **`83.7%` shared family/group tickets** in `Q1`.
- **Missingness & Network Dependence:** `Age` missingness (`136/177` in Class 3) behaves **MAR conditional on `Pclass`** (`Fisher p >= 0.065` inside every class), whereas `Cabin` missingness retains strong within-class selection (`Class 1 p = 0.0299`, `Class 2 p = 0.0071`). Shared-ticket groups exhibit **`63.4%` unanimous survival** vs. `42.8%` random permutation baseline (`p = 0.0000`, `assortativity = 0.5075`).
- **Controlled Ablations ([`06_ml_handoff_ablation_benchmark.md`](reports/findings/06_ml_handoff_ablation_benchmark.md)):** Pruning VIF singularities + explicit EDA interactions lifted `LogisticRegression` `+0.0079` (`0.8245` $\rightarrow$ `0.8324`) and boosted `H4 Core-6` AUC (`0.8977`) / LogLoss (`0.3572`). Submitting `H4 Core-6` (`outputs/submission_h4_core6.csv`, `ref: 59459112`) scored **`0.78947`**, confirming `All-8` bagging diversity (`0.79186` champion in `submission.csv`) prevents a single-passenger flip (`PassengerId 1073`).

---

## Quick Start & QA

```powershell
python -u titanic_pipeline.py                          # Run ML production pipeline end-to-end
python -m pytest -v                                    # Run full ML + Deep EDA test suite (12/12 passing)
python -m ruff check src/ tests/ titanic_pipeline.py   # Lint check (0 issues)
python -m mypy src/eda/ titanic_pipeline.py --ignore-missing-imports  # Type check (0 issues)
python -m kaggle competitions submissions -c titanic   # Inspect Kaggle submission scores
```

---

## Engineering Documentation (`docs/`)

| Document | Focus |
| --- | --- |
| [`docs/PRD.md`](docs/PRD.md) | Objectives, requirements, success metrics & constraints |
| [`docs/architecture.md`](docs/architecture.md) | System components, data flow, preprocessing & trade-offs |
| [`docs/rules.md`](docs/rules.md) | Coding, leakage prevention, reproducibility & Git standards |
| [`docs/design.md`](docs/design.md) | Visualization palette, chart layout & notebook/CLI formatting |
| [`docs/task.md`](docs/task.md) | 15-phase sequential development roadmap |
| [`docs/memory.md`](docs/memory.md) | Persistent project status, resolved bugs & metrics ledger |
| [`docs/data_card.md`](docs/data_card.md) | Dataset schema, missingness, duplicates (`0`) & edge cases |
| [`docs/decisions.md`](docs/decisions.md) | Architectural Decision Records (`ADR-001`–`ADR-006`) |
| [`docs/deployment.md`](docs/deployment.md) | Runtime config, Kaggle CLI workflow & submission history |
| [`docs/methodology.md`](docs/methodology.md) | Feature ablations, regularization & CV evaluation strategy |
| [`docs/security.md`](docs/security.md) | Competition compliance, secrets & dependency posture |
| [`docs/testing.md`](docs/testing.md) | `pytest`, `ruff`, `mypy` & script/notebook parity verification |
