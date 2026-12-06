# Persistent Project Memory — Titanic Survival Prediction

## 1. Project Overview
* **Workspace:** `C:\Users\Lenovo\Downloads\titanic`
* **Goal:** Maximize genuine, leak-free Titanic survival prediction accuracy and Kaggle Public Leaderboard score while upholding full production engineering standards.
* **Entrypoints:** [`titanic_pipeline.py`](../titanic_pipeline.py) (local CLI script) and [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb) (executed Kaggle-ready notebook).

## 2. Current Development Phase & Status
* **Active Phase:** Phase 16 Deep EDA Investigation & Verification Complete (alongside deployed `Routed Regime Ensemble + TicketPrefixKey` at Kaggle Public LB **`0.79186`**).
* **Overall Status:** All automated quality gates (`pytest` **`12/12`**, `ruff` `0` errors, `mypy` `0` errors, both `titanic_master_notebook.ipynb` and `notebooks/titanic_deep_eda.ipynb` `nbconvert` execution, and zero-secret scan) pass cleanly.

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
* Created initial baseline Git commit on `main` (`85dce96`, `62` files) and updated [`README.md`](../README.md) with Deep EDA & ablation highlights.

## 4. Pending / Optional Tasks
* Initial baseline commit (`85dce96`) created; post-commit experimental updates (`outputs/submission_h4_core6.csv`, `README.md`, `docs/`) remain clean and ready for optional follow-up commit if desired.
* `5` daily Kaggle submissions remain (`2026-12-06`).

## 5. Important Technical Decisions (`docs/decisions.md`)
* `ADR-001`–`ADR-006`: Fold-isolated `TitanicFeatureEngineer` (`NameLen` pruned), `gate_wcb_only=True` preventing `PeerWCG_Rate` from bleeding onto adult men, `Ticket` $\rightarrow$ `CohortKey` $\rightarrow$ `PrefixKey` fallback with self-exclusion prior to group selection, and `Routed Regime Ensemble` routing `HasPeerWCG == 1` to `Cohort-Aware All-8` and `HasPeerWCG == 0` to `Structural-Only All-8`.

* `ADR-007` (`docs/decisions.md`): Isolated [`src/eda/`](../src/eda) package, `statsmodels.lowess(it=0)` binary target fix, observed-vs-imputed transparency in Plotly scatter, and offline-bundled Plotly HTMLs.

## 6. Known Issues & Resolutions
* **[RESOLVED] Fold OHE Shape Mismatch & `catboost_info/` Pollution:** Aligned importances via `pd.Series`; disabled runtime logging (`allow_writing_files=False`).
* **[RESOLVED] `NameLen`, Cross-Gender WCG Leakage & Sequential Tickets:** Pruned `NameLen`, added `gate_wcb_only=True`, added `TicketPrefixKey`, achieving **`0.79186`** LB.
* **[RESOLVED] `LOWESS` Flattening Binary Survival Curves (`it=3`):** Iteratively reweighted robust smoothing zeroed binary `0/1` male curves; switched to `it=0`.
* **[RESOLVED] Matplotlib Missing `∝` Glyph Warning & Windows `tabulate` Optionality:** Switched plot strings to ASCII `~` and added internal `_df_to_markdown` helper.

## 7. Lessons Learned
* Testing `GroupKFold(Ticket)` alongside `StratifiedKFold` surfaced both why `Routed Regime Ensemble` beat blending (`0.79186`) and why `0.5075` shared-ticket assortativity inflates naive random splits unless audited under group folds.
* Stratifying seemingly intuitive effects (marginal `Age`, young girls `<=12`, Class-3 `FarePerPerson Q4`, raw `Embarked C vs S`) prevents false causal narratives driven by compositional confounding.
* Controlled CV ablations (`Phase 17`) proved linear models gain materially (`+0.0079`) from VIF pruning + explicit domain interactions and `Core-6` reduces `LogLoss` (`0.3590`), whereas equal-weight blending still beats meta-stacking and `All-8` maintains peak hard-threshold accuracy.

## 8. Blockers & Next Recommended Step
* **Blockers:** None.
* **Next Step:** Ready for your review; optionally run `git add` / `git commit` if you want a baseline Git commit created.
