# Stage 2 — Data Quality Audit & Univariate Profiling Report

## 1. Dataset Structure & Integrity
- **Training Set (`train.csv`):** `891` rows × `12` columns (`285.61 KB`, `PassengerId` `1–891`).
- **Test Set (`test.csv`):** `418` rows × `11` columns (`131.03 KB`, `PassengerId` `892–1309`).
- **Sample Submission (`gender_submission.csv`):** `418` rows × `2` columns (`6.66 KB`).
- **Schema Parity & ID Disjointness:** Feature schemas identical (`True`), train/test IDs disjoint (`True`), test/sample aligned (`True`).

### Column Schema Inventory
| column | train_dtype | train_non_null | train_missing | train_missing_pct | train_nunique | test_missing | test_missing_pct | test_nunique |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PassengerId | int64 | 891 | 0 | 0 | 891 | 0 | 0 | 418 |
| Survived | int64 | 891 | 0 | 0 | 2 | NaN | NaN | NaN |
| Pclass | int64 | 891 | 0 | 0 | 3 | 0 | 0 | 3 |
| Name | object | 891 | 0 | 0 | 891 | 0 | 0 | 418 |
| Sex | object | 891 | 0 | 0 | 2 | 0 | 0 | 2 |
| Age | float64 | 714 | 177 | 19.87 | 88 | 86 | 20.57 | 79 |
| SibSp | int64 | 891 | 0 | 0 | 7 | 0 | 0 | 7 |
| Parch | int64 | 891 | 0 | 0 | 7 | 0 | 0 | 8 |
| Ticket | object | 891 | 0 | 0 | 681 | 0 | 0 | 363 |
| Fare | float64 | 891 | 0 | 0 | 248 | 1 | 0.24 | 169 |
| Cabin | object | 204 | 687 | 77.1 | 147 | 327 | 78.23 | 76 |
| Embarked | object | 889 | 2 | 0.22 | 3 | 0 | 0 | 3 |

## 2. Missingness Investigation (Mechanisms & Stratification)
- **Nullity Co-occurrence (`Age_missing` vs `Cabin_missing`):** Pearson `r = 0.144` (passengers missing `Age` also frequently lack `Cabin`).
- **Train-vs-Test Drift Check:**
| column | train_missing | train_pct | test_missing | test_pct | train_vs_test_fisher_p |
| --- | --- | --- | --- | --- | --- |
| Age | 177 | 19.87 | 86 | 20.57 | 0.7677 |
| Cabin | 687 | 77.1 | 327 | 78.23 | 0.6709 |
| Fare | 0 | 0 | 1 | 0.24 | 0.3193 |
| Embarked | 2 | 0.22 | 0 | 0 | 1 |

### Unadjusted Missingness vs. Survival
| variable | n_missing | rate_when_missing | ci_missing_low | ci_missing_high | n_observed | rate_when_observed | ci_observed_low | ci_observed_high | chi2 | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 177 | 0.2938 | 0.2316 | 0.3647 | 714 | 0.4062 | 0.3707 | 0.4426 | 7.106 | 0.0077 |
| Cabin | 687 | 0.2999 | 0.2668 | 0.3352 | 204 | 0.6667 | 0.5994 | 0.7277 | 87.9415 | 0 |

### Pclass-Stratified Missingness vs. Survival (Checking Class Confounding)
| variable | Pclass | n_missing | miss_pct_in_class | surv_when_missing | n_observed | surv_when_observed | fisher_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 1 | 30 | 13.9 | 0.4667 | 186 | 0.6559 | 0.0654 |
| Age | 2 | 11 | 6 | 0.3636 | 173 | 0.4798 | 0.5432 |
| Age | 3 | 136 | 27.7 | 0.25 | 355 | 0.2394 | 0.8146 |
| Cabin | 1 | 40 | 18.5 | 0.475 | 176 | 0.6648 | 0.0299 |
| Cabin | 2 | 168 | 91.3 | 0.4405 | 16 | 0.8125 | 0.0071 |
| Cabin | 3 | 479 | 97.6 | 0.2359 | 12 | 0.5 | 0.0795 |

> **Mechanism Interpretation (Scientific Caution):**
> - **`Age` Missingness & Class Confounding:** `76.8%` (`136/177`) of missing ages in `train.csv` belong to 3rd-class passengers. Inspecting Fisher exact p-values inside `Pclass = 1`, `2`, and `3` shows whether the unadjusted age-missingness survival drop persists once ticket class is controlled.
> - **`Cabin` Missingness:** Compare stratified Fisher p-values across `Pclass = 1`, `2`, and `3` above to evaluate whether cabin recording remains associated with survival within class.

## 3. Duplicates, Repeated Identifiers & Anomalies
- **Exact / Feature-Only Duplicates:** `0` in train (`0`/`0`), `0` in test (`0`/`0`), `0` across train+test.
- **Repeated `Name` Strings Across Full Manifest:** `4` rows:
| PassengerId | split | Pclass | Name | Age | Ticket |
| --- | --- | --- | --- | --- | --- |
| 290 | train | 3 | Connolly, Miss. Kate | 22 | 370373 |
| 898 | test | 3 | Connolly, Miss. Kate | 30 | 330972 |
| 697 | train | 3 | Kelly, Mr. James | 44 | 363592 |
| 892 | test | 3 | Kelly, Mr. James | 34.5 | 330911 |

- **Shared `Ticket` Strings:** `216` distinct shared tickets covering `596` passengers across the manifest (largest group: Ticket `CA. 2343` with `11` passengers).
- **Zero-Fare Anomalies (`Fare = £0.00`):** `15` rows in train (`1` survivor) and `2` in test. Retained as legitimate edge cases.
- **Age Plausibility & Notation:** `0` invalid ages (`<0` or `>100`); `12` infants (`Age < 1.0`); `33` estimated `xx.5` adult ages.
- **Cabin & Title Edge Cases:** `41` multi-cabin records; `1` passenger on Deck `'T'` (train only); test-only title `['Dona']`.

## 4. Outlier Investigation (IQR & Robust Summaries)
| split | variable | n_valid | median | mad | q1 | q3 | iqr | lower_fence | upper_fence | n_low_outliers | n_high_outliers | pct_outliers | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Age | 714 | 28 | 9 | 20.125 | 38 | 17.875 | -6.688 | 64.812 | 0 | 11 | 1.54 | 0.42 | 80 |
| train | Fare | 891 | 14.454 | 6.904 | 7.91 | 31 | 23.09 | -26.724 | 65.634 | 0 | 116 | 13.02 | 0 | 512.329 |
| train | SibSp | 891 | 0 | 0 | 0 | 1 | 1 | -1.5 | 2.5 | 0 | 46 | 5.16 | 0 | 8 |
| train | Parch | 891 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 213 | 23.91 | 0 | 6 |
| train | FamilySize | 891 | 1 | 0 | 1 | 2 | 1 | -0.5 | 3.5 | 0 | 91 | 10.21 | 1 | 11 |
| test | Age | 332 | 27 | 8 | 21 | 39 | 18 | -6 | 66 | 0 | 2 | 0.6 | 0.17 | 76 |
| test | Fare | 417 | 14.454 | 6.825 | 7.896 | 31.5 | 23.604 | -27.511 | 66.906 | 0 | 55 | 13.19 | 0 | 512.329 |
| test | SibSp | 418 | 0 | 0 | 0 | 1 | 1 | -1.5 | 2.5 | 0 | 11 | 2.63 | 0 | 8 |
| test | Parch | 418 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 94 | 22.49 | 0 | 9 |
| test | FamilySize | 418 | 1 | 0 | 1 | 2 | 1 | -0.5 | 3.5 | 0 | 34 | 8.13 | 1 | 11 |

> **Outlier Assessment:** Maximum observed fare `£512.33` occurs on ticket(s) `['PC 17755']`, shared across `4` passengers in the manifest — confirming raw `Fare` outliers represent legitimate multi-passenger 1st-class suite bookings rather than data errors.

## 5. Univariate Statistical Profiles (`train.csv`)
### Numeric Variables
| variable | count | missing | mean | median | std | variance | min | q25 | q75 | max | iqr | skewness | kurtosis_excess | shapiro_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 714 | 177 | 29.6991 | 28 | 14.5265 | 211.0191 | 0.42 | 20.125 | 38 | 80 | 17.875 | 0.3883 | 0.1686 | 0 |
| Fare | 891 | 0 | 32.2042 | 14.4542 | 49.6934 | 2469.4368 | 0 | 7.9104 | 31 | 512.3292 | 23.0896 | 4.7793 | 33.2043 | 0 |
| FarePerPerson | 891 | 0 | 14.5511 | 8.05 | 13.5751 | 184.2822 | 0 | 7.4958 | 13.825 | 128.0823 | 6.3292 | 3.1568 | 17.3372 | 0 |
| SibSp | 891 | 0 | 0.523 | 0 | 1.1027 | 1.216 | 0 | 0 | 1 | 8 | 1 | 3.6891 | 17.7735 | 0 |
| Parch | 891 | 0 | 0.3816 | 0 | 0.8061 | 0.6497 | 0 | 0 | 0 | 6 | 0 | 2.7445 | 9.7166 | 0 |
| FamilySize | 891 | 0 | 1.9046 | 1 | 1.6135 | 2.6032 | 1 | 1 | 2 | 11 | 1 | 2.7228 | 9.1016 | 0 |
| TicketGroupSize | 891 | 0 | 2.1212 | 1 | 1.7967 | 3.228 | 1 | 1 | 3 | 11 | 2 | 2.2524 | 5.608 | 0 |

### Categorical & Target Variables
| variable | non_null | missing | cardinality | dominant_category | dominant_count | dominant_pct | rare_categories_lt10 | shannon_entropy_bits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Survived | 891 | 0 | 2 | 0 | 549 | 61.62 | 0 | 0.961 |
| Pclass | 891 | 0 | 3 | 3 | 491 | 55.11 | 0 | 1.439 |
| Sex | 891 | 0 | 2 | male | 577 | 64.76 | 0 | 0.936 |
| Embarked | 889 | 2 | 3 | S | 644 | 72.28 | 0 | 1.097 |
| HasCabin | 891 | 0 | 2 | Missing Cabin | 687 | 77.1 | 0 | 0.776 |
| Deck | 891 | 0 | 9 | M | 687 | 77.1 | 2 | 1.355 |
| Title | 891 | 0 | 17 | Mr | 517 | 58.02 | 13 | 1.773 |

## 6. Generated Figures
- [`01_missingness_deep_audit.png`](../figures/01_missingness_deep_audit.png)
- [`02_univariate_numeric_distributions.png`](../figures/02_univariate_numeric_distributions.png)
- [`03_univariate_categorical_profiles.png`](../figures/03_univariate_categorical_profiles.png)