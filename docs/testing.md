# Testing & Verification Plan — Titanic Survival Prediction

## 1. Current Verification Status (Implemented & Passing)
* **Automated `pytest` Suite (`14/14` passing across 6 test modules):**
  * [`tests/test_titanic_pipeline.py`](../tests/test_titanic_pipeline.py): `4` production ML tests (data contracts, feature math edge cases, zero self/validation LOO leakage, script-notebook submission parity).
  * [`tests/test_eda_data_quality.py`](../tests/test_eda_data_quality.py): `3` Stage 2 tests (zero input mutation, missingness mechanism audits, IQR outliers & univariate profiling).
  * [`tests/test_eda_relationships.py`](../tests/test_eda_relationships.py): `2` Stage 3 tests (Cramér's V + BH-FDR, pairwise Odds Ratios, bootstrap CIs & CMH stratification).
  * [`tests/test_eda_advanced.py`](../tests/test_eda_advanced.py): `2` Stage 4 tests (LOWESS/MI/Class-3 fare paradox, PCA/K-Means stability, ticket network permutation, 5-fold GB OOF SHAP).
  * [`tests/test_eda_stage5.py`](../tests/test_eda_stage5.py): `1` Stage 5 report/Plotly test (3 offline Plotly HTMLs keeping `test.csv` label-unknown + 2 evidence-classified synthesis reports).
  * [`tests/test_web_archive_contract.py`](../tests/test_web_archive_contract.py): `2` Atlantic Archive contract & cross-runtime parity tests (verifying JSON schema integrity AND executing `web/src/lib/statistics.ts` via Node `--experimental-strip-types` to prove exact parity [`rel_tol=1e-4, abs_tol=1e-300`] against `scipy.stats.fisher_exact`, `statsmodels` Wilson CI, overlap detection, and empty-slice guards).
* **Rendered Visual, Accessibility & SEO QA (Stages 5.1, 6 & 7):** Real headless Google Chrome (Playwright) verified `0px` horizontal overflow across `1440×900`, `1366×768`, `768×1024`, `390×844`, and `375×812`, `0` console/page/request errors, `0` broken images (`0` missing alt attrs), single `<h1>` & semantic landmarks, keyboard `Tab` Skip-to-Investigation focus & `Esc` dialog closing, HTTP `200` on `/`, `/robots.txt`, `/sitemap.xml`, `/opengraph-image`, `/icon.svg`, and `/data/passenger_manifest_v2.json`, WCAG AA color contrast verification (`>= 4.5:1`), all 5 WAI-ARIA `PopulationExplorer` tabs + outcomes toggle, all 5 Ch 03 presets/guards/drawers, Ch 04 `sex_and_class` drawer trigger, `LOWESS it=0` (`n=714` strict observed denominators), unconditional + `Pclass×Sex` conditional network permutations, `CMH(Pclass)` + `CMH(Pclass×Sex)`, `Age` vs `Cabin` missingness power/MAR cautions, and async Chapter 10 manifest pagination with `418` `Outcome Unknown` safeguard.
* **Stage 8 Release Audit QA (`P0–P2`):** Verified immutable SHA-256 baseline (`titanic_pipeline.py`, `submission.csv`), deterministic two-run CSV-to-JSON equality, `python -m pip check` (`0` issues), `npm --prefix web audit`, Chrome CDP Accessibility Tree (`0` unnamed interactive controls), `743/743` (`100%`) runtime computed WCAG AA contrast checks, modal focus-trap & focus-return verification (`EvidenceDrawer` + `Voyage Index`), `aria-live="polite"` status announcements, Core Web Vitals telemetry (`TTFB 6 ms`, `FCP/LCP 520 ms`, `CLS 0`), strict `Content-Security-Policy` & `nosniff`/`DENY` header verification (`0` violations), and configurable `NEXT_PUBLIC_SITE_URL` Vercel readiness ([`reports/findings/08_stage8_release_audit_report.md`](../reports/findings/08_stage8_release_audit_report.md)).
* **Controlled Next.js 16.5.0 + ESLint 9 & Keyboard ARIA QA (`2026-12-08`–`2026-12-15`):** Passed standalone ESLint 9 (`"lint": "eslint ."`, `0` errors / `0` warnings across `eslint-config-next@16.5.0`), `tsc --noEmit`, Turbopack `next build` (`7/7` static routes), `npm audit --audit-level=moderate` (`0` vulnerabilities, nested `postcss@8.5.23`), `14/14` `pytest`, `ruff`, `mypy`, headless Chromium 5-viewport QA (`723/723` visible computed WCAG AA contrast passes, `0px` overflow, HTTP `200` + CSP across 6 endpoints), AND pure keyboard + ARIA tree verification (`0` broken `aria-controls` refs after fixing [`ArchiveNav.tsx`](../web/src/components/ArchiveNav.tsx), WAI-ARIA `ArrowRight`/`ArrowLeft` `tablist`/`tabpanel` navigation in [`PopulationExplorer.tsx`](../web/src/components/PopulationExplorer.tsx), dialog focus trap, `Skip to Investigation` `#chapter-01` activation, `role="status"` live regions) while preserving SHA-256 hashes on `titanic_pipeline.py` & `submission.csv` ([`09_nextjs16_migration_assessment.md`](../reports/findings/09_nextjs16_migration_assessment.md)).
* **Static Quality Gates:** `python -m ruff check src/ tests/ titanic_pipeline.py`, `python -m mypy src/eda/ titanic_pipeline.py --ignore-missing-imports`, `npm --prefix web run lint`, `npm --prefix web run typecheck`, and `npm --prefix web run build` (`Next.js 16.5.0` Turbopack).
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
