# Final EDA Conclusions, Scientific Limitations & ML Handoff Specification

## 1. Executive Answers to Core Research Questions

1. **Who were the passengers and what was the baseline outcome?**
   - Across the combined manifest of **1,309 passengers** (`891` train, `418` test), Class 3 forms the majority (`54.2%` combined; `55.1%` train), males outnumber females (`64.8%` train), and median passenger age is young (`28.0 yr` train, `27.0 yr` test).
   - Observed training survival is **`38.38%`** (`342 / 891`, 95% Wilson CI: `35.25%–41.62%`). Schema alignment between train and test is clean except for slight test-set skewness toward higher Cabin/Embarked missingness checks (`Embarked` missing `2` train only; `Fare` missing `1` test row `PassengerId 1044`).

2. **What factors most strongly separate survivors from non-survivors?**
   - Multi-method convergence across Cramér's V, Odds Ratios, Mutual Information, and 5-fold CV Gradient Boosting SHAP (`CV5 mean AUC = 0.8886`) consistently ranks **Sex / TitleGroup**, **LogFarePerPerson / Pclass**, **Age (conditional on Sex × Pclass)**, and **HasCabin** as primary signals:

| feature | perm_auc_drop_mean | perm_auc_drop_std | mean_abs_shap | rf_gini_importance |
| --- | --- | --- | --- | --- |
| Sex_female | 0.2147 | 0.0181 | 1.267 | 0.4215 |
| LogFarePerPerson | 0.0375 | 0.0073 | 0.4066 | 0.1423 |
| Pclass | 0.0284 | 0.0051 | 0.3108 | 0.0816 |
| Age_fill | 0.012 | 0.0047 | 0.2432 | 0.1026 |
| HasCabin_num | 0.0027 | 0.0038 | 0.1615 | 0.0631 |
| IsBoy | 0.0144 | 0.006 | 0.1295 | 0.027 |
| FamilySize | 0.0138 | 0.0056 | 0.1231 | 0.0597 |
| EmbarkedCode | 0.0049 | 0.0012 | 0.1162 | 0.022 |
| TicketGroupSize | 0.016 | 0.0088 | 0.1073 | 0.0727 |
| AgeMissing | 0.0011 | 0.0008 | 0.0169 | 0.0075 |

3. **Which naive interpretations fail under rigorous adjustment?**
   - Linear `Age` testing (`MW p=0.1605`) misses sharp child rescue effects for `Master`/boys (`<=12`) and Class-specific steep male decline.
   - Raw `Fare` and naive Class-3 `FarePerPerson` quartiles invert expectations due to unadjusted ticket-sharing by families vs solo third-class adult men.
   - Raw `Embarked` survival lift shrinks materially once stratified by `Pclass`, holding robustly inside Class 3 (`OR=2.603`, `q=0.0014`) while non-significant inside Class 1 (`q=0.112`).

---

## 2. Formal Feature Engineering, Redundancy & Missingness Handoff for ML

### 2.1 Feature Candidate Screen (5-Fold Single-Feature AUC vs Spearman)
| feature | definition | spearman_r | single_feat_cv5_auc |
| --- | --- | --- | --- |
| TitleCode | Normalized social title extracted from Name | -0.0804 | 0.7975 |
| Sex_female | Recorded binary sex | 0.5434 | 0.7667 |
| Fare | Raw total ticket fare | 0.3237 | 0.7143 |
| LogFarePerPerson | log1p(Fare / manifest TicketGroupSize) | 0.2748 | 0.6961 |
| Pclass | Ticket socioeconomic class (1/2/3) | -0.3397 | 0.6813 |
| TicketGroupSize | Co-travelers sharing Ticket across manifest | 0.2159 | 0.661 |
| FamilySize | SibSp + Parch + 1 | 0.1655 | 0.6522 |
| DeckCode | First character of Cabin (M if missing) | -0.3137 | 0.6415 |
| HasCabin_num | Binary flag indicating recorded Cabin | 0.3169 | 0.6369 |
| IsSmallFamily | FamilySize between 2 and 4 | 0.2799 | 0.6351 |
| Age_fill | Age imputed by Pclass x Sex median | -0.0386 | 0.603 |
| IsAlone | FamilySize == 1 | -0.2034 | 0.6023 |

### 2.2 Collinearity & Pruning Guidance (Stage 3 VIF Diagnostics)
| feature | vif |
| --- | --- |
| Pclass | 2.77 |
| Age | 1.333 |
| Fare | 8.128 |
| FarePerPerson | 9.788 |
| SibSp | inf |
| Parch | inf |
| FamilySize | inf |
| TicketGroupSize | 4.61 |
- **Actionable Rule for Linear / Neural / Distance Models:** Never include `SibSp`, `Parch`, and `FamilySize` together without dropping one (`VIF = inf` linear singularity). Prefer `FamilySize` + categorical `FamilyGroup` (`Alone` / `Small 2-4` / `Large 5+`) or explicit `IsAlone`/`IsLargeFamily`, and replace raw skewed `Fare` with `LogFarePerPerson = log1p(Fare / TicketGroupSize)` to stabilize variance (`skewness 4.79 -> ~0.5`).
- **Drop / De-prioritize Uninformative Features:** `TicketIsNumeric` (`MI=0.000`, `CV5 AUC=0.4740`) behaves near random noise unless mapped into structured ticket prefixes or group topology.

### 2.3 Missing-Data Handling Protocol
| Column | Train / Test Missing | Diagnostic Mechanism | Recommended Modeling Strategy |
| --- | --- | --- | --- |
| `Age` | `177 (19.9%)` / `86 (20.6%)` | MAR conditional on `Pclass`/`TitleGroup` | Impute using `TitleGroup x Pclass x Sex` training-fold medians + retain `AgeMissing` indicator for tree models only if CV-verified. |
| `Cabin` | `687 (77.1%)` / `327 (78.2%)` | Class-linked + within-Class 1/2 survival bias | Engineer `HasCabin` binary flag + coarse `Deck` prefix (`Missing` as explicit category; fold sparse `T`/`G` if regularized). |
| `Embarked` | `2 (0.2%)` / `0 (0.0%)` | Isolated train omissions (`Class 1, Female`) | Training mode (`"S"`) or explicit `"Missing"`; zero leverage on aggregate variance. |
| `Fare` | `0 (0.0%)` / `1 (0.2%)` | Single 3rd-Class solo male (`PassengerId 1044`) | Impute test missing Fare using training `Pclass==3 & FamilySize==1` median (`~£7.85–8.05`) inside pipeline `fit`/`transform`. |

---

## 3. Critical Leakage Risks & Cross-Validation Architecture

> [!CAUTION]
> **Two Structural Leakage Hazards Discovered During EDA:**
> 1. **Ticket-Group / Family Outcome Dependence (`assortativity = 0.5075`):** Random `StratifiedKFold` places passengers sharing identical `Ticket` and family survival fate across train and validation splits (`63.4%` unanimous groups), which can overstate generalized single-passenger performance unless audited alongside `StratifiedGroupKFold(groups=Ticket)` or strictly out-of-fold peer aggregation!
> 2. **Target-Encoded Group Features (`PeerWCG`, `TicketSurvival`):** Any feature aggregating `Survived` across surnames, tickets, or Woman-Child-Groups **must** be computed exclusively inside training CV folds during validation — never precomputed across full `train.csv` — or CV scores will suffer severe target leakage.

### Recommended Validation & Modeling Protocol (Handoff to ML Team)
1. **Dual Validation Benchmark:** Evaluate every candidate pipeline under both **Repeated `StratifiedKFold`** (distribution fidelity to Kaggle train/test split) and **`StratifiedGroupKFold(groups=Ticket)`** (leak-free generalization across unseen ticket groups).
2. **High-Priority Modeling Hypotheses to Test Next:**
   - Explicit interaction terms (`Sex x Pclass`, `IsBoy x Pclass`, `Sex x SmallFamily`) should close the gap between linear/GAM baselines and tree ensembles.
   - Regularized OOF/fold-safe peer group signals (using manifest `TicketGroupSize` + fold-safe Woman-Child-Group survival among observed training peers) merit controlled ablation given the verified `63.4%` vs `42.8%` (`p=0.0000`) network homogeneity.
   - Calibrated stacking of diverse inductive biases (regularized logistic/GAM on pruned orthogonal features + depth-constrained GBDT/RF) should outperform single high-variance trees on this small `n=891` sample.

---

## 4. Explicit Limitations of This Investigation
- **No Test Labels Available:** All supervised associations, SHAP profiles, and single-feature AUCs rest solely on `train.csv` (`n=891`); train-to-test shift checks confirm `PassengerId 1044` Fare missingness and structural stability, not label drift.
- **No Causal Identification:** Results measure observational predictive structure in historical survival records (`1912` RMS Titanic passenger manifest), not causal counterfactual effects.
- **Small Sample Ceiling (`n=891`):** High-order (`3+` way) interactions quickly drop into single-digit counts (`n < 15`), limiting statistical power and raising variance for deep nonlinear splits.
