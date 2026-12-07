# Data Card — Titanic Passenger Manifest Dataset

## 1. Dataset Origin & Source
* **Origin:** Historical passenger manifest records from the RMS *Titanic* maiden voyage (April 1912), adapted from the `titanic3` statistical dataset curated by **Thomas Cason** (University of Virginia) and **Prof. Frank E. Harrell Jr.** ([Vanderbilt Biostatistics](https://hbiostat.org/data/)) from *Encyclopedia Titanica* and Michael A. Findlay's passenger research in Eaton & Haas (*Titanic: Triumph and Tragedy*, 1994).
* **Source & Competition Host:** **Will Cukierski (2012)**, Kaggle Competition — [*Titanic - Machine Learning from Disaster*](https://www.kaggle.com/competitions/titanic) (`https://www.kaggle.com/competitions/titanic/data`).
* **License & Terms:** Competition datasets (`train.csv`, `test.csv`, `gender_submission.csv`) remain governed by [Kaggle Competition Rules & Terms of Use](https://www.kaggle.com/terms) (Competition, Educational, and Non-Commercial Use); original repository code, notebooks, and web visualizations are licensed separately under the root [`LICENSE`](../LICENSE) (**MIT License**).

## 2. Dataset Structure & Size
| File | Dimensions | Size on Disk | `PassengerId` Range | Purpose |
| --- | --- | --- | --- | --- |
| [`train.csv`](../train.csv) | `891` rows × `12` columns | `61,194` bytes | `1` – `891` | Labeled training dataset |
| [`test.csv`](../test.csv) | `418` rows × `11` columns | `28,629` bytes | `892` – `1309` | Unlabeled competition test set |
| [`gender_submission.csv`](../gender_submission.csv) | `418` rows × `2` columns | `3,258` bytes | `892` – `1309` | Example submission (`36.36%` survival; assumes all and only females survive) |

* **ID Disjointness:** Verified `0` overlapping `PassengerId` values between `train.csv` and `test.csv`; `test.csv` column order equals `train.csv` minus `Survived`.

## 3. Target Variable & Class Distribution
* **Target (`Survived`):** Binary `int64` (`0` = Perished, `1` = Survived).
* **Distribution in `train.csv` (`N = 891`):**
  * `0` (Perished): `549` (`61.62%`)
  * `1` (Survived): `342` (`38.38%`)
* **Imbalance Assessment:** Mild class imbalance (`~38:62`), handled cleanly via stratified K-fold splits without aggressive synthetic resampling.

## 4. Feature Descriptions & Data Types
| Column | Dtype (`train.csv`) | Definition & Verified Observations |
| --- | --- | --- |
| `PassengerId` | `int64` | Unique passenger identifier (`1..891` train, `892..1309` test); excluded as a model feature except for LOO row identification. |
| `Pclass` | `int64` | Ticket class (`1` = Upper, `2` = Middle, `3` = Lower). Train: `{1: 216, 2: 184, 3: 491}`; Test: `{1: 107, 2: 93, 3: 218}`. |
| `Name` | `object` | Full name string containing family surname and social title (`Mr`, `Miss`, `Mrs`, `Master`, etc.). |
| `Sex` | `object` | Binary recorded sex (`male`: `577` train / `266` test; `female`: `314` train / `152` test). |
| `Age` | `float64` | Age in years (fractional if $< 1$; `xx.5` if estimated). Train (`n=714`): mean `29.70`, median `28.00`, range `0.42–80.00`. Test (`n=332`): mean `30.27`, median `27.00`, range `0.17–76.00`. |
| `SibSp` | `int64` | Count of siblings/spouses aboard. |
| `Parch` | `int64` | Count of parents/children aboard (`0` for children traveling solely with a nanny). |
| `Ticket` | `object` | Ticket identifier (`681` unique in train, `363` unique in test); frequently shared across families and companions. |
| `Fare` | `float64` | Total ticket fare in GBP (shared across passengers on the same `Ticket`). Train (`n=891`): mean `32.20`, median `14.45`, max `512.33`. Test (`n=417`): mean `35.63`, median `14.45`, max `512.33`. |
| `Cabin` | `object` | Cabin code(s) (`147` unique in train, `76` unique in test); first character identifies ship deck (`A–G`, rare `T` in train). |
| `Embarked` | `object` | Port (`S`: `644` train / `270` test; `C`: `168` train / `102` test; `Q`: `77` train / `46` test). |

## 5. Missing Values & Duplicate Records
* **Duplicate Records:** Verified `0` exact full-row duplicates and `0` feature-only duplicates (excluding `PassengerId`) in both `train.csv` and `test.csv`.
* **Missingness Audit:**
  * `Age`: `177` (`19.9%`) missing in train; `86` (`20.6%`) missing in test.
  * `Cabin`: `687` (`77.1%`) missing in train; `327` (`78.2%`) missing in test.
  * `Embarked`: `2` (`0.2%`) missing in train (`PassengerId` `62` & `830`, both Class 1, `Ticket=113572`); `0` in test.
  * `Fare`: `0` missing in train; `1` (`0.2%`) missing in test (`PassengerId 1044`, `Storey, Mr. Thomas`, Class 3, `Embarked=S`).

## 6. Data Quality, Limitations & Biases
* **Zero-Fare Tickets & Name Homonyms:** `15` rows in `train.csv` (`6.7%` survival) and `2` rows in `test.csv` carry `Fare = 0.0`; `4` rows share identical names across splits (`Connolly, Miss. Kate` and `Kelly, Mr. James`) with distinct ages, tickets, and fares, confirming true homonyms rather than duplicates.
* **Unseen Categorical Edge Cases:** Test set contains title `Dona` (`1` row), absent in `train.csv`; train set contains single-row deck `'T'`, absent in test.
* **Divergent Missingness Mechanisms (`Age` vs. `Cabin`):** `Age` missingness (`177` train; `136/177` in Class 3) is non-significant inside every `Pclass` (`Fisher p >= 0.065`), consistent with **MAR conditional on `Pclass`**. Conversely, `Cabin` missingness (`687` train) retains strong survival association inside Class 1 (`p = 0.0299`) and Class 2 (`p = 0.0071`), indicating latent selection/recording bias (MNAR risk).
* **Shared-Ticket Manifest Topology & Fare Paradox:** Combining `train + test` yields `216` multi-passenger ticket groups covering `596` passengers (largest group `CA. 2343`: `11` passengers; `PC 17755` `£512.33` shared by `4`). Inside Class 3, `FarePerPerson` `Q4` (`£8.05`, `15.0%` surv) appears worse than `Q1` (`£5.30`, `28.5%` surv) because `67.5%` of `Q4` consists of solo adult males paying full single steerage berths vs. `83.7%` shared tickets (`18.7%` solo males) in `Q1`.
* **Sample Size Limitation:** `891` training examples restrict high-order (`3+`-way) subgroup counts (e.g., Class 2 Large Family `n=2`, Class 3 Cabin `n=12`) and require regularized modeling.

## 7. Data Leakage Considerations
* **No External Ground Truth:** Although historical Titanic survival records exist publicly on the internet, Kaggle rules strictly forbid hand-labeling or external lookups.
* **Target-Free Manifest Features:** `TicketGroupSize` and `CohortSize` count structural co-travelers across `train + test` feature columns using **zero** `Survived` labels.
* **Supervised Group Features:** `PeerWCG_Rate` is fit solely inside each CV training fold and uses Leave-One-Out `PassengerId` subtraction so no training passenger observes their own `Survived` label and validation/test rows never contribute target counts.
