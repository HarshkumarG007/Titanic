# Deployment & Operations Guide — Titanic Survival Prediction

## 1. Deployment Strategy
This repository supports **two complementary targets**:
1. **Batch ML & Competition Pipeline (`titanic_pipeline.py` & `titanic_master_notebook.ipynb`):** Regenerates EDA reports, model diagnostics, and [`submission.csv`](../submission.csv) (`0.79186` Public LB) locally or in Kaggle Notebooks (`/kaggle/input/titanic`, `/kaggle/working`).
2. **The Atlantic Archive Web Application (`web/` — `Next.js 16.5.0` App Router + Turbopack, Hosted on Vercel):** Serves Chapters `00–12` using split static JSON payloads (`src/data/atlantic_archive_core_v2.json` for zero-latency SSR + `/data/passenger_manifest_v2.json` fetched asynchronously for Ch 10 Manifest Ledger), generated `/opengraph-image`, `/robots.txt`, `/sitemap.xml`, dynamic `VERCEL_URL` / `NEXT_PUBLIC_SITE_URL` resolution ([`web/src/lib/siteUrl.ts`](../web/src/lib/siteUrl.ts)), standalone ESLint 9 (`"lint": "eslint ."`), OWASP HTTP security headers & CSP (`web/next.config.ts`), Vercel root framework configuration (`web/vercel.json`), and configurable `NEXT_PUBLIC_SITE_URL` (`web/.env.example`).
   * **Live Vercel Portfolio Deployment (`ssoProtection: preview`):** Project `titanic` (`prj_Lxr6Hz1F9SLSWzcQmGEPKAOQaR53`, root [`web/`](../web), team `harsh-kumar-g`), live public `.vercel.app` portfolio domain **`https://titanic-five-omega.vercel.app`** (`HTTP 200` without login, CSP/HSTS active), while branch/preview builds retain Vercel SSO protection (`deploymentType: preview`). No custom domain configured.
   ```powershell
   $env:NEXT_PUBLIC_SITE_URL="https://your-domain.vercel.app"   # optional canonical override
   npm --prefix web run lint
   npm --prefix web run typecheck
   npm --prefix web run build
   npm --prefix web run start   # Serves local production build at http://localhost:3000
   ```

## 2. Environment Configuration & Runtime Requirements
* **OS Verified:** Windows (`C:\Users\Lenovo\Downloads\titanic`) + Linux-compatible path discovery (`/kaggle/input/titanic`, `/kaggle/working`).
* **Python Version:** Python `3.13.5` (local verified); compatible with Python `3.10+` Kaggle environments.
* **Verified Local Libraries:**
  * `pandas==2.3.3`, `numpy==2.2.4`, `scipy==1.15.2`, `scikit-learn==1.6.1`
  * `lightgbm==4.6.0`, `xgboost==3.0.5`, `catboost==1.2.8`, `optuna==4.5.0`
  * `matplotlib==3.10.6`, `seaborn==0.13.2`, `plotly==6.3.1`, `missingno==0.5.2`, `statsmodels==0.14.5`, `shap==0.52.0`, `networkx==3.5`, `nbformat==5.10.4`, `nbconvert==7.16.6`
  * Dev tools installed: `pytest==9.1.1`, `ruff==0.16.1`, `mypy==2.3.0`
  * Submission CLI installed: `kaggle==2.2.5` (`kagglesdk==0.1.39`)
* **Runtime Environment Variables:** `LOKY_MAX_CPU_COUNT=4` (set automatically inside script/notebook to prevent Windows `wmic` subprocess noise).

## 3. Dependency Installation (`requirements.txt`)
Pinned dependencies are declared in [`requirements.txt`](../requirements.txt):
```powershell
python -m pip install -r requirements.txt
```
Optional boosting imports (`lightgbm`, `xgboost`, `catboost`) still degrade gracefully if omitted.

## 4. Configuration Management
* **`ProjectPaths.discover()`:** Automatically checks if `/kaggle/input/titanic` and `/kaggle/working` exist:
  * **Kaggle Mode:** Reads from `/kaggle/input/titanic`, writes outputs to `/kaggle/working/outputs`, writes submission to `/kaggle/working/submission.csv`.
  * **Local Mode:** Reads from script/notebook directory, writes outputs to `./outputs`, writes submission to `./submission.csv`.
* **Stage Selection CLI:** `--stage all|baseline|eda|train|verify` (default `all`).

## 5. Model Artifact Management
* **Current Behavior:** Models are trained across `10` Stratified + `10` GroupKFold splits in memory (`~65s` total pipeline runtime) and predictions are averaged onto `test.csv`. `CatBoostClassifier` sets `allow_writing_files=False` so no `catboost_info/` directory is emitted.
* **Generated Outputs:**
  * `submission.csv` and `outputs/submission_final.csv`
  * `outputs/submission_baseline.csv`
  * `outputs/model_comparison.csv`, `outputs/eda_summary.md`, and `outputs/{eda_plots,model_plots}/*.png`

## 6. Release & Submission Procedures
1. Execute `python -u titanic_pipeline.py` (or `python -m jupyter nbconvert --to notebook --execute --inplace titanic_master_notebook.ipynb`).
2. Confirm Stage 4 outputs `ALL KAGGLE SUBMISSION CHECKS PASSED` (`418` rows, exact `PassengerId` `892–1309`, zero NaNs, `{0, 1}` integer dtype).
3. Submit to Kaggle using either path:
   * **Web UI (Active Ready Path):** Upload [`submission.csv`](../submission.csv) at `https://www.kaggle.com/competitions/titanic/submissions`.
   * **Kaggle CLI (Verified Active):** `kaggle==2.2.5` configured via `%USERPROFILE%\.kaggle\access_token` (outside repository):
     ```powershell
     python -m kaggle competitions submit -c titanic -f submission.csv -m "Routed Regime Ensemble + TicketPrefixKey (CV 0.8586, LL 0.3595)"
     python -m kaggle competitions submissions -c titanic
     ```
     *Submission History:*
     * `ref: 59908250` (`2026-12-15 07:37:39`): Phase 18 `outputs/submission_c6.csv` (`C6 Top-6 w/ RF + Forensic Slices 3×10 Bagged`, `10f 0.8620`, `LL 0.3577`) $\rightarrow$ `0.78468` (`7` passenger diffs vs `59457892` champion; `outputs/submission_c1b_30f.csv` produced `0` diffs)
     * `ref: 59459112` (`2026-12-06 21:15:35`): Auxiliary `outputs/submission_h4_core6.csv` (`H4 Core-6 3×10 Bagged`, `AUC 0.8977`, `LL 0.3572`) $\rightarrow$ `0.78947` (`1` passenger diff vs `59457892` champion)
     * `ref: 59457892` (`2026-12-06 20:31:31`): `Routed Regime Ensemble + TicketPrefixKey` $\rightarrow$ **`0.79186`** Public LB (**Best**, `+0.02871` vs `0.76315`)
     * `ref: 59457552` (`2026-12-06 20:20:13`): `Routed Regime Ensemble` (without `TicketPrefixKey`) $\rightarrow$ `0.78468`
     * `ref: 59457229` (`2026-12-06 20:08:26`): `Dual-Regime 50/50 Blend` $\rightarrow$ `0.77990`
     * `ref: 59456417` (`2026-12-06 19:42:53`): Initial `All-8 Diverse Soft-Vote` $\rightarrow$ `0.78468`
     * `ref: 49806120` (`2026-01-18 04:24:28`): Prior account baseline $\rightarrow$ `0.76315`

## 7. Rollback Strategy
* If the final ensemble underperforms on Kaggle Public Leaderboard or encounters an unexpected error, fall back to [`outputs/submission_baseline.csv`](../outputs/submission_baseline.csv) (Stage 1 `RandomForest`, `0.8305` 10-fold CV) or retain the existing Kaggle submission (`0.76315`) while diagnosing CV-vs-LB differences.

## 8. Deployment Limitations
* Not designed for real-time single-passenger HTTP inference (transductive `TicketGroupSize`/`CohortSize` maps assume full manifest batch access).
* Kaggle CLI commands require network access (outside Standard Sandbox Mode) and daily submission quotas apply (`10/day`; `9` remaining on `2026-12-15`).
* Live Vercel portfolio project `titanic` (`https://titanic-five-omega.vercel.app`) serves the production `.vercel.app` URL publicly while scoping Vercel SSO Protection exclusively to preview deployments (`deploymentType: "preview"`, no custom domain configured).
