# Testing & Verification Plan — Titanic Survival Prediction

## 1. Current Verification Status (Implemented & Passing)
* **Automated `pytest` Suite (`12/12` passing across 5 test modules):**
  * [`tests/test_titanic_pipeline.py`](../tests/test_titanic_pipeline.py): `4` production ML tests (data contracts, feature math edge cases, zero self/validation LOO leakage, script-notebook submission parity).
  * [`tests/test_eda_data_quality.py`](../tests/test_eda_data_quality.py): `3` Stage 2 tests (zero input mutation, missingness mechanism audits, IQR outliers & univariate profiling).
  * [`tests/test_eda_relationships.py`](../tests/test_eda_relationships.py): `2` Stage 3 tests (Cramér's V + BH-FDR, pairwise Odds Ratios, bootstrap CIs & CMH stratification).
  * [`tests/test_eda_advanced.py`](../tests/test_eda_advanced.py): `2` Stage 4 tests (LOWESS/MI/Class-3 fare paradox, PCA/K-Means stability, ticket network permutation, 5-fold GB OOF SHAP).
  * [`tests/test_eda_stage5.py`](../tests/test_eda_stage5.py): `1` Stage 5 test (3 offline Plotly HTMLs keeping `test.csv` label-unknown + 2 evidence-classified synthesis reports).
* **Static Quality Gates:** `python -m ruff check src/ tests/ titanic_pipeline.py` (`All checks passed!`, `0` errors) and `python -m mypy src/eda/ titanic_pipeline.py --ignore-missing-imports` (`0` errors).
* **End-to-End Execution:** Verified [`titanic_pipeline.py`](../titanic_pipeline.py), [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb), and [`notebooks/titanic_deep_eda.ipynb`](../notebooks/titanic_deep_eda.ipynb) via `nbconvert` (exit code `0`, `10` embedded PNGs, `0` error cells).

## 2. Unit Testing (Implemented)
Covered in `test_feature_engineering_edge_cases_and_pruned_columns`:
* `TITLE_MAP` normalization (verifying rare test-only title `"Dona"` maps to `"Noble"`, `"Mlle"`/`"Ms"` $\rightarrow$ `"Miss"`, unknown titles $\rightarrow$ `"Rare"`).
* Stateless feature math (`FamilySize == SibSp + Parch + 1`, `IsAlone`, `FarePerPerson == Fare / max(TicketGroupSize, 1)`, `HasCabin`, `Deck` `'T'` $\rightarrow$ `'Rare_Deck'`).

## 3. Data Validation Tests
* Verify `train.csv` (`891 × 12`), `test.csv` (`418 × 11`), `gender_submission.csv` (`418 × 2`).
* Assert `0` duplicate rows, `0` overlapping `PassengerId`s, and exact column alignment.
* Assert `Survived` contains strictly `{0, 1}` without nulls.

## 4. Data Preprocessing & Zero-Leakage Tests (Critical)
* **No Validation/Test Label Exposure:** Fit `TitanicFeatureEngineer` on a slice `X_tr, y_tr` and verify `fit_wcb_y_by_pid_` contains zero `PassengerId`s from `X_va` or `test`.
* **Leave-One-Out Isolation Proof:** Flip a training passenger's label `y_tr[i]` and assert that passenger `i`'s transformed `PeerWCG_Rate` remains **strictly invariant** (proving zero self-target leakage).
* **Edge-Case Resilience:** Verify `TitanicFeatureEngineer.transform` handles missing `Age`, missing `Fare` (`PassengerId 1044`), missing `Embarked`, and single-row subsets without raising exceptions.

## 5. Model Validation & Performance Regression Tests
* Assert Stage 1 `Baseline LogisticRegression` 10-fold CV accuracy $\ge 0.79$.
* Assert Stage 3 `Routed Regime Ensemble` 10-fold OOF accuracy $\ge 0.85$ (`0.8586`), `GroupKFold(Ticket)` $\ge 0.82$ (`0.8272`), `ROC-AUC >= 0.89` (`0.8947`), and `LogLoss <= 0.37` (`0.3595`).

## 6. Reproducibility & Parity Tests
* Run `titanic_pipeline.py` twice with `RANDOM_STATE = 42` and assert identical `submission.csv` outputs.
* Verify `submission.csv` produced by `titanic_master_notebook.ipynb` equals `outputs/submission_final.csv` from `titanic_pipeline.py`.

## 7. End-to-End & Integration Acceptance Criteria
A release candidate passes QA when:
1. `python -u titanic_pipeline.py` exits with code `0` and generates all 6 plots (`01`–`06`), `outputs/eda_summary.md`, `outputs/model_comparison.csv`, and `submission.csv`.
2. `python -m jupyter nbconvert --to notebook --execute --inplace titanic_master_notebook.ipynb` and `notebooks/titanic_deep_eda.ipynb` exit with code `0`.
3. Stage 4 submission checks pass (`418` rows, `['PassengerId', 'Survived']`, exact `892–1309` alignment, integer `{0, 1}`, predicted survival rate within reasonable bounds around `38.38%`).
4. `python -m pytest -v`, `python -m ruff check src/ tests/ titanic_pipeline.py`, and `python -m mypy src/eda/ titanic_pipeline.py --ignore-missing-imports` pass with `0` failures.
