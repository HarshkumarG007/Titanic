# Development Rules & AI Engineering Guidelines

## 1. AI Assistant Responsibilities
* Inspect the workspace and verify facts before proposing or implementing changes.
* Complete **one authorized task at a time** from `docs/task.md`; never execute future roadmap phases autonomously.
* Update `docs/task.md`, `docs/memory.md`, and affected `docs/*.md` files (including `docs/decisions.md` for architectural changes) after meaningful work.
* Never fabricate file contents, symbol names, or unexecuted test results.

## 2. Coding Standards & Naming Conventions
* Target Python `3.13+` with `from __future__ import annotations`, explicit type hints, and concise docstrings explaining *why* non-obvious decisions exist.
* Naming conventions: `snake_case` for functions, variables, and modules; `PascalCase` for classes/dataclasses (`TitanicFeatureEngineer`, `ProjectPaths`); `UPPER_SNAKE_CASE` for module constants (`RANDOM_STATE`, `TITLE_MAP`).
* Format and lint checks (when invoked): `ruff` (`ruff 0.16.1` installed) and `mypy` (`mypy 2.3.0` installed).
* Keep functions focused, single-purpose, and shallowly nested; avoid duplicated logic inside the same module.

## 3. Project Organization
* Keep raw Kaggle competition inputs (`train.csv`, `test.csv`, `gender_submission.csv`) strictly read-only in the root directory.
* Route all generated plots, reports, intermediate baselines, and metric tables into `outputs/`.
* Keep final Kaggle-ready upload file at root `submission.csv` (and backup copy `outputs/submission_final.csv`).
* Store all project governance and architecture documents in `docs/`.

## 4. Dependency Management & Preferred Libraries
* Reuse the existing verified Python stack (`pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `matplotlib`, `seaborn`, `nbformat`, `nbconvert`, `pytest`).
* Do **not** introduce new external packages unless justified in `docs/decisions.md` and approved by the user.
* Guard optional external boosting imports cleanly or declare pinned versions once `requirements.txt` is approved and created.

## 5. Error Handling & Logging Standards
* Use standard Python `logging` (`logging.getLogger("titanic_pipeline")`) rather than ad-hoc debug prints when extending production components.
* Suppress noisy non-actionable library chatter (e.g., `LOKY_MAX_CPU_COUNT=4` to avoid Windows `wmic` lookup warnings; `matplotlib.category` set to `WARNING`), while **never** silencing genuine data schema errors or assertion failures.
* Fail loudly on contract violations (missing columns, row count mismatches, NaN predictions).

## 6. Documentation Requirements
* Maintain consistency across all 12 files in `docs/` and `README.md`.
* Preserve accurate existing content during edits; mark unknown or unverified claims explicitly.
* Document both *Currently Implemented* vs *Planned* behavior clearly.

## 7. Testing & Reproducibility Requirements
* Every data transformation or feature engineering change must be verified against:
  1. Zero train-to-validation/test target leakage.
  2. End-to-end execution of `titanic_pipeline.py` and `titanic_master_notebook.ipynb`.
  3. Stage 4 submission invariant assertions.
* Use fixed `RANDOM_STATE = 42` for all CV splitters and stochastic estimators.

## 8. Git Practices & Code Modification Rules
* Inspect `git status` before modifying tracked files (once Git is initialized); never run destructive Git commands (`reset --hard`, force-push, discarding user edits) or auto-commit without explicit user authorization.
* Never delete existing user files without explicit permission.
* Do not refactor working code (`titanic_pipeline.py`, `titanic_master_notebook.ipynb`) outside the authorized task scope.
* Rules against unnecessary complexity: avoid heavy frameworks, deep nested tuning grids that overfit `891` rows, or redundant abstraction layers.

## 9. Data Handling & Model Development Standards
* **Zero Leakage Mandate:** All imputers, scalers, encoders, and supervised cohort statistics must `.fit()` exclusively on training folds.
* **Competition Integrity:** Strictly prohibit hand-labeling test rows or querying external historical Titanic survival records.
* **Evaluation Discipline:** Track `Accuracy`, `ROC-AUC`, `LogLoss`, and `F1` together; never optimize threshold or hyperparameters greedily on a single fold.
* **Notebook/Script Parity:** Whenever modeling logic changes in `titanic_pipeline.py`, explicitly update or verify parity with `titanic_master_notebook.ipynb`.
