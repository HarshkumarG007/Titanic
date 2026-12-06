# Machine Learning Methodology — Titanic Survival Prediction

## 1. Research & Experimentation Strategy
Development followed an incremental, evidence-driven progression avoiding premature complexity:
1. **Baseline First (`Stage 1`):** Establish an honest leak-free reference (`LogisticRegression` `0.8024`, `RandomForest` `0.8305`) above the prior Kaggle score (`0.76315`).
2. **EDA Before Feature Design (`Stage 2`):** Quantify missingness mechanisms, interaction signals (`Sex × Pclass`), age survival spikes (`Master` / children), shared-ticket fare distortion, and non-linear family size effects.
3. **Controlled Feature Ablations (`Stage 3`):** Measure every feature group on identical repeated stratified folds (`Accuracy`, `ROC-AUC`, and `LogLoss`) before including it in the production pipeline:
   * *Baseline raw features (`LogisticRegression`):* `3×10-fold Acc = 0.8010` (`AUC = 0.8519`, `LogLoss = 0.4481`)
   * *+ Rich structural domain features (`add_wcg_signal=False`, `LogisticRegression`):* `3×10-fold Acc = 0.8230` (`AUC = 0.8794`, `LogLoss = 0.4052`); `GradientBoosting = 0.8403`
   * *+ Leave-One-Out `PeerWCG_Rate` (`add_wcg_signal=True`, `alpha=2.0`, `gate_wcb_only=True`, `+ TicketPrefixKey` fallback, `NameLen` pruned):*
     * `Routed Regime Ensemble`: **`3×10-fold Acc = 0.8575`** (`LogLoss = 0.3583`), **`10-fold Acc = 0.8586`** (`AUC = 0.8947`, `LogLoss = 0.3595`), **`GroupKFold(Ticket) = 0.8272`**, and Kaggle Public LB **`0.79186`**.

## 2. Data Preprocessing & EDA Methodology
* **Audit Scope:** Schema parity, `PassengerId` disjointness, duplicate checks (`0` duplicates), missingness comparison (`train` vs `test` covariate drift check), and rare-value discovery (`Dona` in test, Cabin `'T'` in train).
* **Fold-Isolated Imputation:**
  * `Age`: Hierarchical fold median (`(Title, Pclass)` $\rightarrow$ `(Sex, Pclass)` $\rightarrow$ global fold median), plus explicit `AgeMissing` binary flag.
  * `Fare`: Hierarchical fold median (`(Pclass, Embarked)` $\rightarrow$ `Pclass` $\rightarrow$ global fold median), plus `IsZeroFare`.
  * `Embarked`: Training fold mode.
* **Encoding & Scaling:** Numeric features standardized via `StandardScaler` (essential for `LogisticRegression` and `SVC`); categoricals encoded via `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

## 3. Feature Engineering
* **Demographics & Titles:** Normalized `Title` (`Mr`, `Miss`, `Mrs`, `Master`, `Officer_Prof`, `Noble`), `Sex_Pclass`, `AdultMale`, `WomanOrBoy`, `IsChild` (`<= 12`), `IsYoungBoy` (`male` & `<= 14`), `AgeBin`, `Age_x_Pclass`.
* **Group & Economic Corrections:** `FamilySize`, `IsAlone`, `FamilyGroup` (`Alone`, `Small`, `Large`), manifest `TicketGroupSize`, `CohortSize` (`Surname + Pclass + rounded Fare`), `EffectiveGroupSize`, `IsSharedTicket`, `FarePerPerson = Fare / max(TicketGroupSize, 1)`, `LogFare`, `LogFarePerPerson`.
* **Cabin & Name Signals:** `HasCabin` (capturing MNAR socioeconomic status), `Deck` (with `'T'` mapped to `Rare_Deck`), `CabinCount`, `HasParens`, `TicketIsNumeric` (`NameLen` pruned after `3×10` and `GroupKFold` ablations confirmed it added small-N variance).
* **Smoothed LOO Peer Survival (`PeerWCG_Rate`, `HasPeerWCG`):** Computed strictly on training-fold `WomanOrBoy` outcomes across `Ticket` $\rightarrow$ `CohortKey` (`Surname + Pclass + Fare`) $\rightarrow$ `PrefixKey` (`Pclass + Ticket[:-1] + Fare`), excluding self by `PassengerId` before counting peers, applying Laplace smoothing (`alpha = 2.0`), and gating strictly to `WomanOrBoy == 1` (`gate_wcb_only=True`) so adult men never inherit female/child survival rates.

## 4. Model Selection & Regularization Rationale
Because `N = 891` is small and noisy, every model is **deliberately regularized** and spans distinct inductive biases:
* **Linear & Kernel:** `LogisticRegression(C=0.25)` and `SVC(C=1.0, kernel="rbf", probability=True)`.
* **Bagged Trees:** `RandomForestClassifier(max_depth=6, min_samples_leaf=3)` and `ExtraTreesClassifier(max_depth=7, min_samples_leaf=2)`.
* **Gradient Boosted Trees:** `GradientBoostingClassifier(max_depth=3, lr=0.03, subsample=0.8)`, `LGBMClassifier(max_depth=4, num_leaves=10, min_child_samples=15, reg_alpha=0.5, reg_lambda=1.5)`, `XGBClassifier(max_depth=3, min_child_weight=3, reg_alpha=0.5, reg_lambda=1.5)`, and `CatBoostClassifier(depth=4, l2_leaf_reg=5.0)`.
* **Ensembling & Routing:** Evaluates `Structural-Only All-8` (`add_wcg_signal=False`) and `Cohort-Aware All-8` (`add_wcg_signal=True`) independently across `StratifiedKFold(10)` and `GroupKFold(10, groups=Ticket)`. **`Routed Regime Ensemble`** routes `HasPeerWCG == 1` (`WomanOrBoy` with training peers) to `Cohort-Aware All-8` and all others (`HasPeerWCG == 0`) to `Structural-Only All-8`.

## 5. Validation Methodology & Evaluation Metrics
* **Validation Splits:** `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` + `GroupKFold(n_splits=10)` (by `Ticket`) in Stage 3; `RepeatedStratifiedKFold(n_splits=10, n_repeats=3)` in Stage 1 and offline feature ablations.
* **Metrics Tracked (`Routed Regime Ensemble`):**
  * **10-Fold Stratified Accuracy (`0.8586`)** & **3×10-Fold Accuracy (`0.8575`)** (`0.79186` Kaggle Public LB).
  * **GroupKFold(Ticket) Accuracy (`0.8272`)**: Measures unseen-ticket generalization.
  * **ROC-AUC (`0.8947`) & LogLoss (`0.3595` / `0.3583` `3×10`)**: Ensures well-calibrated probabilities.
  * **F1-Score (`0.8037`) & Confusion Matrix:** `507` TN, `42` FP, `84` FN, `258` TP.

## 6. Hyperparameter Strategy & Reproducibility
* **No Aggressive Grid/Optuna Overfitting:** Although `optuna 4.5.0` is installed, extensive automated tuning on `891` rows risks overfitting CV folds; conservative domain-grounded regularization parameters are kept explicit and inspectable.
* **Reproducibility:** Fixed `RANDOM_STATE = 42` everywhere; verified identical `submission.csv` output from both Python script and Jupyter notebook.

---

## 7. Deep EDA & Statistical Inference Methodology (`src/eda/`)
Alongside the production ML pipeline, [`src/eda/`](../src/eda) and [`notebooks/titanic_deep_eda.ipynb`](../notebooks/titanic_deep_eda.ipynb) implement a six-stage statistical audit strictly isolated from `test.csv` outcome labels:
1. **Stage 2 — Data Quality & Univariate Profiling (`data_quality.py`):** Wilson 95% binomial CIs, train-vs-test missingness drift checks, stratified Fisher exact tests for within-class MAR vs. MNAR diagnostics, IQR/MAD outlier profiling, and Shannon entropy.
2. **Stage 3 — Formal Inference & Confounding (`relationship_analysis.py`):** Bias-corrected Bergsma Cramér's V, Odds Ratios (`Haldane-Anscombe` fallback), `2,000`-resample bootstrap CIs for survival differences, Benjamini-Hochberg FDR ($q$), VIF multicollinearity audits (`SibSp`/`Parch`/`FamilySize` `VIF = inf`), and Cochran-Mantel-Haenszel (`CMH`) stratified tests (`Embarked C vs S`).
3. **Stage 4 — Nonlinear, Unsupervised & Network Discovery (`multivariate_discovery.py`):** `LOWESS (it=0)` continuous curves, Mutual Information vs. Spearman rank screening, PCA + K-Means (`k=3`, `20`-bootstrap 80% resample `ARI = 0.9875`), NetworkX shared-ticket outcome permutation testing (`63.4%` unanimous vs. `42.8%` random, `p = 0.0000`, `assortativity = 0.5075`), and exploratory OOF 5-fold Gradient Boosting `SHAP` + Permutation Importance + `PDP`/`ICE`.
4. **Stage 5 — Interactive Visual Storytelling & Evidence Calibration (`interactive_and_story.py`):** Standalone offline Plotly HTML explorations (`reports/interactive/01`–`03`) and tiered evidence classification reports (`reports/findings/04`–`05`) explicitly distinguishing `Strongly supported`, `Moderately supported`, `Exploratory`, `Weak or uncertain`, and `Not supported` findings.
