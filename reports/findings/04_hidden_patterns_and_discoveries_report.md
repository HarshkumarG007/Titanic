# Hidden Patterns, Confounding Resolutions & Evidence Classification Report

## Executive Scope
This report synthesizes **Phase 10 (Hidden Patterns & Feature Discovery)**, **Phase 12 (Confounding & Alternative Explanations)**, and **Phase 15 (Limitations & Evidence Calibration)** across the verified **Kaggle Titanic** dataset (`train.csv`: n=891, baseline survival 38.38% [95% Wilson CI: 35.25%–41.62%]; `test.csv`: n=418 with labels withheld).

Every claim below reflects strictly verified computations from Stages 2–4. Unlabeled test rows are used **only** for schema checks, missingness profiling, unsupervised ticket-group counts (`TicketGroupSize`), and network topology — never for outcome claims.

---

## 1. Unified Evidence Classification Matrix

| Discovery | Tier | Sample Size | Key Metric | Alternative Explanations / Caveats |
| --- | --- | --- | --- | --- |
| Sex / TitleGroup primary disparity | Strongly supported | n=891 (314 F, 577 M) | V=0.565 (Title), OR=12.35, OOF SHAP=1.267 | Confounded slightly upward with Class (higher F share in Class 1/2), yet extreme inside every Pclass. |
| Pclass socioeconomic survival gradient | Strongly supported | n=891 (216 / 184 / 491) | V=0.337, q=1.21e-22 | Physically couples deck height, boat access, cabin proximity, and fare paid. |
| Age nonlinearity & Sex x Class x Child interaction | Strongly supported | n=714 observed Age (177 missing) | Global MW p=0.1605 (NS) vs Class 2 boys 100.0% (n=9) -> adults 6.7% (n=90) | Marginal Age test completely hides boy priority; 24.7% Age missingness is heavily Class-3 skewed. |
| Shared-ticket group survival homophily | Strongly supported | 134 train groups (344 pax) | 63.4% unanimous vs 42.8% perm (p=0.0000, assort=0.5075) | Partly shared Sex/Pclass, partly coordinated boarding/evacuation; poses severe CV leakage if ungrouped. |
| Missingness mechanism split (Age vs Cabin) | Strongly supported | Age miss=177, Cabin miss=687 | Age within-class Fisher p >= 0.065; Cabin within Class 1/2 p = 0.0299 / 0.0071 | Cabin recording correlates with survival even inside Class 1 & 2 (not pure MAR by class alone). |
| Class-3 FarePerPerson Q4 inversion | Strongly supported | n=491 (Class 3 quartiles) | Q4 £8.05 (15.0% surv) < Q1 £5.30 (28.5% surv) | Resolved by TicketGroupSize & solo males: Q4 is 67.5% solo adult men vs 18.7% in Q1. |
| Embarked C vs S differential | Moderately supported | n=889 (2 missing Embarked) | CMH OR=1.906 (p=0.0006); Class 1 OR NS (q=0.112), Class 3 significant (q=0.0014) | Driven largely by Class 1/3 passenger mix and Cherbourg vs Southampton Class 3 demographics/titles. |
| Female Child (<=12) apparent survival drop | Moderately supported | n=32 girls <=12 (C1=1, C2=8, C3=23) | Overall girl 59.4% < female >12 77.7%, driven by C3 girls (47.8%, n=23) | Simpson's-style composition confounding: 23/32 girls <=12 traveled in 3rd Class (many in large families). |
| FamilySize non-monotonic (Small 2-4 vs Large 5+) | Moderately supported | Small n=292, Large n=62 | FamilyGroup V=0.285; Small 57.9% vs Large 16.1% | 54 of 62 Large-family rows are 3rd Class (7.4% survival); Class 2 Large is 100% on tiny n=2. |
| AgeMissing indicator as standalone predictor | Exploratory | n=177 missing Age (76.8% in Class 3) | Single-feat CV5 AUC=0.5379, perm AUC drop=0.0011 | Mostly acts as a Class-3 proxy; adds marginal gain once Pclass, Sex, and FarePerPerson are present. |
| TicketIsNumeric & Class-3 HasCabin | Weak or uncertain | C3 HasCabin n=12 | TicketIsNumeric MI=0.000 / AUC=0.4740; C3 HasCabin p=0.0795 | Underpowered sparse subgroups and formatting noise; treat as non-reliable unless proven out-of-fold. |
| Linear Age hypothesis & Raw Fare collinearity | Not supported | n=714 Age / n=891 VIF | Global Age MW p=0.1605; FamilySize/SibSp/Parch VIF=inf; Fare VIF=8.13 | Linear monotonic Age assumption fails completely; raw SibSp+Parch+FamilySize creates exact singularity. |

---

## 2. Deep-Dive on Key Non-Obvious Discoveries & Alternative Explanations

### 2.1 The Marginal Age Illusion vs. Conditional Boy-Priority Survival
- **Naive view:** Global `Age` shows negligible bivariate association with survival (Mann-Whitney p=0.1605, rank-biserial r=-0.0618, `MI` = 0.0392 vs `abs(Spearman r)` = 0.0386).
- **Resolved mechanism:** Conditioning jointly on `Sex`, `Pclass`, and the child boundary (`<=12`) exposes one of the sharpest structural interactions in the dataset:
  - In **2nd Class**, male children `<=12` survived at **100.0% (n=9)** compared with **6.7% (n=90)** among older males (`>12`).
  - Conversely, among **females `<=12`**, the apparent marginal drop (`59.4%` vs `77.7%` for females `>12`) is driven by **class composition**: 23 of 32 recorded young girls traveled in **3rd Class** (`47.8%` survival) versus only 1 in 1st Class (`0.0%`) and 8 in 2nd Class (`100.0%`).
- **Residual caveat:** Age is missing on **177 of 891 training passengers (19.9%)**, with **136 of 177 missing rows concentrated in Class 3**. Age-stratified subgroup counts omit those rows when analyzed un-imputed.

### 2.2 The Class-3 FarePerPerson Q4 Paradox (Resolved)
| FareQuartile | n | median_fare_pp | survival_rate | male_pct | solo_male_pct | shared_ticket_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 (Lowest) | 123 | 5.3 | 0.2846 | 0.5691 | 0.187 | 0.8374 |
| Q2 | 142 | 7.3271 | 0.2887 | 0.6901 | 0.5986 | 0.2676 |
| Q3 | 106 | 7.8958 | 0.2358 | 0.8019 | 0.7075 | 0.0472 |
| Q4 (Highest) | 120 | 8.05 | 0.15 | 0.7833 | 0.675 | 0.2083 |
- **Paradox:** Inside Class 3, highest per-person fares (`Q4`, median `£8.05`) exhibit **worse survival (`15.0%`)** than lowest per-person fares (`Q1`, median `£5.30`, **`28.5%`**).
- **Resolution:** Inspecting passenger composition across Class-3 `FarePerPerson` quartiles reverses the naive economic interpretation:
  - `Q4` is dominated by **solo adult males (`67.5%`)** paying standard single-berth adult steerage rates (`~£7.8–8.05`) without family or shared-ticket companions (`20.8%` shared tickets).
  - `Q1` contains **`83.7%` shared tickets** and only **`18.7%` solo males**, dividing multi-berth or child-discounted tickets across women and children.

### 2.3 Missingness Diagnostic Asymmetry (`Age` vs. `Cabin`)
| variable | Pclass | n_missing | miss_pct_in_class | surv_when_missing | n_observed | surv_when_observed | fisher_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 1 | 30 | 13.9 | 0.4667 | 186 | 0.6559 | 0.0654 |
| Age | 2 | 11 | 6 | 0.3636 | 173 | 0.4798 | 0.5432 |
| Age | 3 | 136 | 27.7 | 0.25 | 355 | 0.2394 | 0.8146 |
| Cabin | 1 | 40 | 18.5 | 0.475 | 176 | 0.6648 | 0.0299 |
| Cabin | 2 | 168 | 91.3 | 0.4405 | 16 | 0.8125 | 0.0071 |
| Cabin | 3 | 479 | 97.6 | 0.2359 | 12 | 0.5 | 0.0795 |
- **`Age` missingness** is strongly confounded with `Pclass` (`76.8%` of missing Ages are in Class 3), **yet within every single class**, survival between missing-Age and observed-Age passengers is **not statistically significant** (`p >= 0.065`). Thus `Age` missingness behaves approximately **MAR conditional on Pclass**.
- **`Cabin` missingness** persists significantly **within Class 1 (`p=0.0299`) and Class 2 (`p=0.0071`)**, indicating `Cabin` recording reflects latent historical survival/documentation bias (survivor recollection, ticket class sub-tiers, or officer lists — **MNAR/unmeasured confounding risk**).

### 2.4 Latent Population Archetypes & Shared-Ticket Networks
- **PCA & Clustering (fitted strictly without `Survived`):** First 4 PCs capture **89.5%** variance. `k=3` K-Means achieves strong structural separation (`silhouette=0.4256`, `bootstrap ARI=0.9875` across 20 80%-resamples), separating:
  - *Upper-Class Cabin Elite* (`66.8%` survival),
  - *Mixed-Class Group & Family Travelers* (`53.4%` survival), and
  - *Solo 3rd/2nd-Class Non-Cabin Male Travelers* (`21.6%` survival).
- **Shared-Ticket Graph (`train.csv`):** Across `134` shared-ticket components (`344` passengers), **`63.4%` had unanimous outcomes** (all survived or all perished) compared to `42.8%` under random label permutation (`p=0.0000`, `assortativity=0.5075`).

---

## 3. Risks of Overinterpretation & Analytical Guardrails
1. **Small-Subgroup Instability:** `Class 2 Large Family (5+)` has `n=2` (`100%` survival), `Deck T` has `n=1`, `Class 3 Cabin` has `n=12`, and `Embarked == NaN` has `n=2`. No generalizable rule should be inferred from these tiny slices.
2. **Observational Non-Causality:** Associations such as `HasCabin -> Survival` inside Class 1 or `Embarked C vs S` reflect unmeasured historical confounders (berth deck proximity to staircases, survivor-reported cabin numbers, nationality/language clustering) rather than direct causal intervention.
3. **Name Homonyms != Same Person:** 4 rows share identical names (`Connolly, Miss. Kate` across train/test; `Kelly, Mr. James` across train/test) with distinct `PassengerId`, `Age`, `Ticket`, and `Fare` values — proving they are distinct individuals, not duplicate leaks.
