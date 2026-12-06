# Controlled ML Handoff Ablation Benchmark (Read-Only Evaluation)

## 1. Objective & Isolation Guarantee
Following Stage 5 ([`05_eda_conclusions_and_ml_handoff.md`](05_eda_conclusions_and_ml_handoff.md)), this controlled study tested whether four Deep EDA engineering hypotheses improve out-of-fold generalization over the deployed champion (`Routed Regime Ensemble + TicketPrefixKey`, Public LB `0.79186`), **without modifying [`titanic_pipeline.py`](../../titanic_pipeline.py) or [`submission.csv`](../../submission.csv)**.

Every configuration was evaluated cleanly across identical CV harnesses with zero test-label exposure:
1. **`10-Fold StratifiedKFold (seed=42)`** — matches headline pipeline CV split.
2. **`3×10 RepeatedStratifiedKFold (30 folds)`** — reduces single-split variance across `n=891`.
3. **`10-Fold StratifiedGroupKFold (groups=Ticket)`** — evaluates generalization across unseen ticket groups (`0.5075` survival assortativity control).

---

## 2. Experimental Matrix

| Experiment | Description of Controlled Change |
| --- | --- |
| **`Ctrl: Pipeline Baseline (All-8)`** | Exact [`titanic_pipeline.py`](../../titanic_pipeline.py) features (`25` numeric + `8` categorical + `PeerWCG_Rate`/`HasPeerWCG` at `smoothing_alpha=2.0`) and `All-8` models, plus nested OOF `LogisticRegression` meta-stacking check. |
| **`H1: VIF & Noise Pruned (All-8)`** | Removed exact VIF singularities (`SibSp`, `Parch`), raw/untransformed skewed fare duplicates (`Fare`, `FarePerPerson` keeping `LogFare` + `LogFarePerPerson`), `CabinCount`, and noise indicator `TicketIsNumeric` (`CV5 AUC = 0.4740`). |
| **`H2: Pruned + EDA Interactions (All-8)`** | Added `6` fold-safe Stage 3–4 interactions onto `H1`: `BoyLe12`, `BoyClass12` (`100%` boy survival regime), `SoloAdultMaleP3`, `FemaleSmallFam`, `EmbarkedC_P3`, and `HasCabin_P12`. |
| **`H3: Baseline + EDA Interactions (All-8)`** | Added the `6` Stage 3–4 interactions directly onto unpruned `Ctrl` features (+ nested OOF meta-stacking test). |
| **`H4: Core-6 Orthogonal Blend (Pruned+Inter)`** | Used `H2` features while dropping higher-variance bagging trees (`RandomForest`, `ExtraTrees`), keeping orthogonal `LogisticRegression + SVC (RBF) + GradientBoosting + LightGBM + XGBoost + CatBoost`. |
| **`H5: Alpha=4.0 Peer Smoothing (Pruned+Inter)`** | Doubled Laplace shrinkage on `PeerWCG_Rate` (`smoothing_alpha = 4.0` vs `2.0`) on top of `H2`. |

---

## 3. Empirical Results

| Experiment | `10f` Routed Acc | `3×10` Routed Acc | `3×10` Routed AUC | `3×10` Routed LogLoss | `3×10` Struct Acc | `3×10` LR Struct Acc | `3×10` LR LogLoss | `SGKF10` Struct Acc | `SGKF10` Struct LogLoss | `SGKF10` Routed Acc | `SGKF10` Routed LogLoss | `3×10` Stack Acc / LL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`Ctrl: Pipeline Baseline (All-8)`** | **0.8586** | **0.8526** | 0.8945 | 0.3612 | 0.8358 | 0.8245 | 0.4053 | **0.8384** | 0.4133 | **0.8451** | 0.4082 | 0.8504 / 0.3654 |
| **`H1: VIF & Noise Pruned (All-8)`** | 0.8575 | 0.8511 | 0.8950 | 0.3608 | 0.8343 | 0.8283 | 0.4019 | 0.8373 | 0.4122 | 0.8440 | **0.4069** | — |
| **`H2: Pruned + EDA Interactions (All-8)`** | 0.8563 | 0.8511 | 0.8956 | 0.3607 | 0.8354 | **0.8324** | **0.4014** | 0.8373 | 0.4119 | 0.8429 | **0.4069** | — |
| **`H3: Baseline + EDA Interactions (All-8)`** | 0.8575 | 0.8519 | 0.8946 | 0.3616 | 0.8358 | 0.8294 | 0.4046 | 0.8373 | 0.4134 | 0.8429 | 0.4083 | 0.8507 / 0.3657 |
| **`H4: Core-6 Orthogonal Blend (Pruned+Inter)`** | 0.8563 | 0.8519 | **0.8970** | **0.3590** | **0.8361** | **0.8324** | **0.4014** | 0.8373 | **0.4115** | 0.8418 | 0.4070 | — |
| **`H5: Alpha=4.0 Peer Smoothing (Pruned+Inter)`** | 0.8563 | 0.8511 | 0.8955 | 0.3610 | 0.8354 | **0.8324** | **0.4014** | 0.8373 | 0.4119 | 0.8429 | **0.4069** | — |

---

## 4. Scientific Interpretation & Decision

### What the Ablations Confirmed
1. **VIF Pruning + Explicit EDA Interactions Substantially Improve Linear Models (`+0.0079` Acc):**
   - `LogisticRegression` improved monotonically from `0.8245` (`LL = 0.4053`) $\rightarrow$ `0.8283` (`LL = 0.4019`, `H1` VIF pruning) $\rightarrow$ **`0.8324`** (`LL = 0.4014`, `H2` pruning + EDA interactions).
   - Comparing `H2` (`0.8324`) vs. `H3` (`0.8294` without VIF pruning) verifies that removing `SibSp`/`Parch`/raw `Fare` redundancy complements explicit interaction terms cleanly on parametric models.
2. **`Core-6 Orthogonal Blend (H4)` Improves Calibration & Ranking:**
   - Dropping redundant bagging forests (`RandomForest`, `ExtraTrees`) on `H2` features achieved the best **`3×10` Routed ROC-AUC (`0.8970` vs `0.8945`)**, lowest **`3×10` Routed LogLoss (`0.3590` vs `0.3612`)**, lowest unseen-ticket **`SGKF10` Structural LogLoss (`0.4115` vs `0.4133`)**, and highest **`3×10` Structural-Only Accuracy (`0.8361` vs `0.8358`)**.

### What the Ablations Refuted
1. **Binary Threshold Accuracy Ceiling (`0.50` Cutoff):** None of `H1`–`H5` beat `Ctrl` (`0.8586` 10f / `0.8526` `3×10` / `0.8451` `SGKF10`) on raw binary accuracy (`-0.0007` to `-0.0015`, roughly `1` passenger flip across `n=891`). Tree ensembles already carve discrete `SibSp`/`Parch`/`Fare` counts cleanly.
2. **Nested Meta-Stacking Overfits `n=891`:** Learning out-of-fold logistic meta-weights (`3×10` `0.8504`, `LL = 0.3654` on `Ctrl`; `0.8507`, `LL = 0.3657` on `H3`) underperformed uniform equal-weight averaging (`0.8526`, `LL = 0.3612`), empirically validating `ADR-003`.
3. **Heavier Peer Smoothing (`alpha=4.0`):** `H5` worsened probability calibration (`0.3607` $\rightarrow$ `0.3610`) without any gain over `alpha=2.0`.

---

## 5. Actionable Recommendation & Live Kaggle Verification
- **Live Auxiliary Submission (`outputs/submission_h4_core6.csv`):** Trained across `30` folds (`3×10` bagged `H4 Core-6`), achieving OOF `Acc = 0.8541`, `AUC = 0.8977`, `LogLoss = 0.3572`, and differing from [`submission.csv`](../../submission.csv) (`0.79186`) on **only `1` passenger** (`PassengerId 1073`, `Compton, Mr. Alexander Taylor Jr`, flipped to `1`).
- **Observed Kaggle Public LB (`ref: 59459112`):** **`0.78947`** vs. Champion `Ctrl` **`0.79186`** (`ref: 59457892`) — an exact `1 / 418` (`-0.00239`) score difference proving empirically that removing bagging forests (`RandomForest`, `ExtraTrees`) caused a boundary adult-male false positive.
- **Final Production Decision:** Retain [`titanic_pipeline.py`](../../titanic_pipeline.py) and [`submission.csv`](../../submission.csv) unchanged as the verified **`0.79186`** champion.
