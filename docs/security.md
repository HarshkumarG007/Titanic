# Security & Compliance Assessment — Titanic Survival Prediction

## 1. Data Security & Competition Rules Compliance
* **Public Historical Dataset:** `train.csv` and `test.csv` contain 1912 RMS *Titanic* manifest records obtained via Kaggle (`titanic` competition).
* **Anti-Cheating Compliance:** Under Kaggle competition rules, looking up actual historical survival answers externally or hand-labeling test records is prohibited. This repository relies **exclusively** on `train.csv` and `test.csv` supplied by Kaggle.

## 2. Privacy & Sensitive Information Handling
* **Living PII:** None. All records pertain to 1912 passengers already published in Kaggle's public competition dataset.
* **Personal Credentials:** No Kaggle usernames passwords, tokens, or API keys are stored anywhere in project code, outputs, or documentation.

## 3. Secret & Environment Variable Management
* **Kaggle API Credentials:** `access_token` is stored strictly outside the repository at `%USERPROFILE%\.kaggle\access_token` (never stored inside `C:\Users\Lenovo\Downloads\titanic`, never committed, and never logged by project scripts).
* **Chat Exposure Caution:** Because an API token string was pasted into chat during setup, rotate/regenerate the token in Kaggle Profile → Settings whenever convenient after completing work.
* **Environment Variables:** Only `LOKY_MAX_CPU_COUNT=4` is set in process memory to suppress Windows `wmic` subprocess calls.

## 4. Dependency & Supply Chain Security
* **Installed Packages:** Standard PyPI ecosystem libraries (`pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `matplotlib`, `seaborn`, `nbformat`, `nbconvert`).
* **Pinned Packages:** Pinned versions are declared in [`requirements.txt`](../requirements.txt) so numerical behavior stays deterministic across environments.
* **No Unsafe Deserialization:** Pipeline currently runs directly from source CSVs without loading untrusted external `.pkl` or `.joblib` binaries (`pickle` RCE vector avoided).

## 5. Application & Model Security Considerations
* **Command Execution Surface:** `titanic_pipeline.py` uses `argparse` with restricted enum choices (`--stage {all,baseline,eda,train,verify}`) and `Path` operations with no shell interpolation (`subprocess` is not invoked by project code).
* **Notebook Execution Safety:** `titanic_master_notebook.ipynb` executes strictly deterministic local file I/O (`train.csv`, `test.csv`, `gender_submission.csv`) with zero network calls.
* **Model Integrity:** `TitanicFeatureEngineer` validates `PassengerId` alignment and prevents target leakage; Stage 4 assertions guarantee valid `{0, 1}` output schema before submission.

## 6. Security Limitations
* **Repository Hygiene:** `.gitignore` is initialized and excludes caches, `catboost_info/`, `.pytest_cache/`, and secret patterns; working tree remains intentionally uncommitted pending user instruction.
* **Static & QA Scans:** `ruff` (`src/`, `tests/`, `titanic_pipeline.py`), `mypy`, and `pytest` (`12/12` tests incl. zero-leakage LOO and test-anonymity checks) pass cleanly.
* **Competition Token Reminder:** Because an API token string was pasted into chat during earlier setup, rotate it in Kaggle Account Settings when convenient.
