# Out-of-Fold Error Forensics & `>0.79186` Candidate Experiment Design

## 1. Executive Objective
This report documents targeted out-of-fold (OOF) error forensics performed against the **`0.79186`** champion (`Routed Regime Ensemble + TicketPrefixKey`, [`submission.csv`](../../submission.csv), `10-fold Acc = 0.8586`, `ROC-AUC = 0.8947`, `LogLoss = 0.3595`, Confusion Matrix `[[507, 42], [84, 258]]`), and isolates new zero-leakage candidate architectures strictly outperforming `Ctrl` across 30-fold (`3×10`) and 50-fold (`5×10`) repeated CV plus unseen-ticket `StratifiedGroupKFold(10, groups=Ticket)`.

---

## 2. OOF Error Profile of the `0.79186` Champion (`126 / 891` Errors)

### 2.1 Top Misclassification Clusters (`10f`, `42 FP` / `84 FN`)
| `HasPeerWCG` | Sex | Pclass | Error Type | Count | Underlying Domain Pattern Identified |
| --- | --- | --- | --- | --- | --- |
| `0` | male | 3 | FN (`Pred 0, Surv 1`) | 35 | Solo steerage survival anomalies + shared male-only `Ticket 1601` group (`4` FNs at `p = 0.3485–0.4429`) |
| `0` | male | 1 | FN (`Pred 0, Surv 1`) | 32 | Observed younger Class-1 males (`Age <= 40` survives ~`50–52%`) lumped near missing-Age median (`~22%` survival) |
| **`0`** | **female** | **3** | **FP (`Pred 1, Died 0`)** | **22** | **Largest precision leak (`22 FP` vs `5 FN`): solo Southampton women (`37.5%` surv, `n=16`) & high-fare-per-person solo steerage (`FarePP > £8.05`, `31.25%` surv, `n=16`)** |
| `0` | male | 2 | FN (`Pred 0, Surv 1`) | 8 | Isolated adult 2nd-class male survivors (`p ~ 0.11–0.17`) |
| `0` | male | 1 | FP (`Pred 1, Died 0`) | 7 | Borderline Class-1 adult males (`n=7`) |
| `0` | female | 2 | FP (`Pred 1, Died 0`) | 5 | Sparse Class-2 female fatalities |
| `0` | female | 3 | FN (`Pred 0, Surv 1`) | 5 | Lone Class-3 female survivors missed near boundary (`p ~ 0.48`) |
| `1` | *all* | *all* | *FP + FN* | 12 | `PeerWCG` cohort mismatches (`5` in `female_P3`: `3 FN`, `2 FP`; `2` `female_P1` FP; `1` `female_P2` FP; `2` `male_P3` mixed; `2` `Ticket`/`Prefix` misses like `#808`, `#504`) |

### 2.2 Per-Model 3×10 Routed Benchmark (Exposing Weak Ensemble Members)
| Model Family | `3×10` Routed Accuracy | `3×10` Routed LogLoss | Diagnostic Observation |
| --- | --- | --- | --- |
| **`GradientBoosting`** | **`0.8533`** | `0.3611` | Strongest single classifier on `3×10` CV |
| **`CatBoost`** | **`0.8526`** | **`0.3593`** | Best single-model probability calibration |
| **`SVC (RBF)`** | `0.8515` | `0.3921` | Strong boundary geometry |
| `LogisticRegression` | `0.8470` | `0.3687` | Clean parametric regularizer |
| `RandomForest` | `0.8462` | `0.3729` | Critical stabilizer against Class-1 male FPs (`Compton, Mr.`) |
| `LightGBM` | `0.8462` | `0.3683` | Complementary leaf-wise trees |
| `XGBoost` | `0.8444` | `0.3642` | Slightly weaker on depth-3 small-`n` routed splits |
| **`ExtraTrees`** | **`0.8421`** | **`0.3788`** | Weakest individual classifier (random splits add noise) |

*Threshold Check (`10f` OOF):* `thr = 0.50` (`0.8586`) strictly outperforms `0.45` (`0.8552`), `0.48` (`0.8563`), `0.52` (`0.8552`), `0.54` (`0.8552`), and `0.55` (`0.8552`) — no threshold shift is warranted.

---

## 3. Seven-Configuration Discovery Benchmark (`3×10` & `SGKF10`)

Candidate engineering & ensemble hypotheses tested cleanly without touching `titanic_pipeline.py` or `submission.csv`:

| Config | `10f` Routed Acc | `3×10` Routed Acc | `3×10` Routed AUC | `3×10` Routed LL | `3×10` Struct Acc | `SGKF10` Routed Acc | `SGKF10` Routed LL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Ctrl: All-8 Champion Baseline` | `0.8586` | `0.8526` | `0.8945` | `0.3612` | `0.8358` | `0.8451` | `0.4082` |
| `C1a: Drop ExtraTrees (7-Model)` | `0.8575` | `0.8522` | `0.8952` | `0.3603` | `0.8358` | `0.8462` | `0.4083` |
| **`C1b: Top-6 w/ RF (Drop ET+XGB)`** | **`0.8608`** | **`0.8560`** | **`0.8951`** | **`0.3604`** | **`0.8391`** | **`0.8474`** | `0.4085` |
| `C2: All-8 + Forensic Slice Feats` | `0.8597` | `0.8526` | `0.8942` | `0.3603` | `0.8388` | **`0.8474`** | `0.4083` |
| `C3: All-8 + Male Companion Ticket` | `0.8575` | `0.8526` | `0.8942` | `0.3610` | `0.8358` | `0.8451` | `0.4080` |
| `C4: All-8 Logit-Space Mean` | `0.8575` | `0.8522` | `0.8951` | `0.3604` | `0.8358` | `0.8451` | `0.4105` |
| `C5: No-ET + Slice + MaleComp` | **`0.8608`** | `0.8545` | `0.8945` | **`0.3592`** | **`0.8410`** | `0.8440` | `0.4083` |

*(Where `Forensic Slice Feats` = `[MaleP1_ObsLe40, CabinOdd, FemaleP3_SoloS, FemaleP3_HighFarePP]` and `Male Companion Ticket` = LOO exact-ticket outcome across the `28` label-free male-only shared tickets.)*

---

## 4. Head-to-Head 50-Fold (`5×10` CV) & `test.csv` Diff Analysis

Validating the two strongest new candidate designs over `50` stratified folds + `SGKF10`:

| Candidate | `10f` Acc (`AUC` / `LL`) | `5×10` Routed Acc | `5×10` Routed AUC | `5×10` Routed LL | `5×10` Struct Acc | `SGKF10` Routed Acc (`LL`) | Test Diff vs. `0.79186` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Ctrl (All-8)` | `0.8586` (`0.8947` / `0.3595`) | `0.8527` | `0.8950` | `0.3608` | `0.8364` | `0.8451` (`0.4082`) | `0` (`36.12%` surv) |
| **`C1b (Top-6 w/ RF)`** | **`0.8608`** (`0.8957` / `0.3586`) | **`0.8557`** | **`0.8957`** | `0.3600` | `0.8388` | **`0.8474`** (`0.4085`) | `0` under 10f *(test probs unbagged across 5×10)* |
| **`C6 (Top-6 w/ RF + Forensic Slices)`** | **`0.8620`** (`0.8946` / **`0.3568`**) | `0.8541` | `0.8947` | **`0.3596`** | **`0.8415`** | `0.8451` (`0.4084`) | **`8` passengers** (`35.17%` surv) |

### Exact `8` Test Passengers Modified by `C6` (`10f` Split, Preserving Unseen Labels)
1. **Six Class-3 Solo Southampton Women Flipped `1` $\rightarrow$ `0` (`p = 0.281–0.416`):**
   - `928` (`Roth, Miss. Sarah A`), `979` (`Badman, Miss. Emily Louisa`), `1017` (`Cribb, Miss. Laura Alice`), `1030` (`Drapkin, Miss. Jennie`), `1091` (`Rasmussen, Mrs.`), `1160` (`Howard, Miss. May Elizabeth`).
2. **Two Class-1 Observed Young Men (`<= 40`, Cherbourg) Flipped `0` $\rightarrow$ `1` (`p = 0.504–0.586`):**
   - `960` (`Tucker, Mr. Gilbert Milligan Jr`, `31.0`), `1144` (`Clark, Mr. Walter Miller`, `27.0`).

---

## 5. Next Candidate Recommendation (Ready for Authorization)
- **Champion `submission.csv` (`0.79186` LB) remains untouched** until authorized to test a new submission (`5` daily Kaggle submissions remain).
- **Two Concrete Candidate Submissions Designed:**
  1. **`C1b (Top-6 w/ RF — Drop ExtraTrees & XGBoost)`:** Cleanest variance-reduction upgrade (**`0.8557`** 50-fold Acc, **`0.8474`** SGKF10, **`0.8957`** AUC — strictly beats `Ctrl` on every 50-fold metric, worth testing with `30`-fold bagging).
  2. **`C6 (Top-6 w/ RF + Forensic Slice Features)`:** Targets the exact `#1/#2` OOF error clusters (**`0.8620`** 10f Acc, **`0.8415`** 50-fold Struct Acc, lowest `5×10` `LogLoss = 0.3596`), flipping `8` high-leverage borderline test rows (`Female P3 Solo S` and `Male P1 <= 40 C`).

---

## 6. Empirical Kaggle LB Verification Outcomes (`2026-12-15`)
* **`C6` Submitted & Evaluated ([`outputs/submission_c6.csv`](../../outputs/submission_c6.csv), `Submission ref: 59908250`):**
  * **Local 30-Fold (`3×10`) Metrics:** `10f Rep0 Acc = 0.8620`, `3×10 Bagged OOF Acc = 0.8519`, `AUC = 0.8945`, `LL = 0.3577`, `3×10 Struct Mean Acc = 0.8410` (`34.93%` predicted survival, `7` test flips vs. champion: `928, 979, 1017, 1030, 1091, 1160` $\rightarrow$ `0`; `960` $\rightarrow$ `1`).
  * **Kaggle Public LB Score:** **`0.78468`** (`-0.00718` vs. champion **`0.79186`**), demonstrating that adding OOF-derived forensic slice indicators overfit training partitions relative to the unseen test distribution.
* **`C1b` Generated (`3×10` Bagged, [`outputs/submission_c1b_30f.csv`](../../outputs/submission_c1b_30f.csv)):**
  * **Local 30-Fold Metrics:** `10f Rep0 Acc = 0.8608`, `3×10 Bagged OOF Acc = 0.8530`, `AUC = 0.8954`, `LL = 0.3587`, `3×10 Struct Mean Acc = 0.8391`.
  * **Test Diff vs. `0.79186` Champion:** **`0` passenger differences** across all `418` rows (`151/418`, `36.12%` predicted survival), confirming no separate submission needed and keeping [`titanic_pipeline.py`](../../titanic_pipeline.py) and [`submission.csv`](../../submission.csv) (`ref: 59457892`, **`0.79186`**) intact as the active champion.
