# Stage 4 — Advanced Discovery, Nonlinearity, Clustering & ML-Assisted Insights

## 1. Nonlinear Signal vs Linear Correlation (`Mutual Information`)
| feature | mutual_info | abs_spearman_r | spearman_r | nonlinearity_ratio |
| --- | --- | --- | --- | --- |
| TitleCode | 0.1684 | 0.0804 | -0.0804 | 2.095 |
| Sex_num | 0.1509 | 0.5434 | 0.5434 | 0.278 |
| Fare | 0.1356 | 0.3237 | 0.3237 | 0.419 |
| LogFarePerPerson | 0.1291 | 0.2748 | 0.2748 | 0.47 |
| TicketGroupSize | 0.0586 | 0.2159 | 0.2159 | 0.271 |
| Pclass | 0.0581 | 0.3397 | -0.3397 | 0.171 |
| HasCabin_num | 0.0493 | 0.3169 | 0.3169 | 0.155 |
| FamilySize | 0.0478 | 0.1655 | 0.1655 | 0.289 |
| Age_imputed | 0.0392 | 0.0386 | -0.0386 | 0.784 |
| SibSp | 0.0232 | 0.0889 | 0.0889 | 0.261 |
| IsAlone | 0.0206 | 0.2034 | -0.2034 | 0.101 |
| Parch | 0.0164 | 0.1383 | 0.1383 | 0.118 |
| EmbarkedCode | 0.0142 | 0.1602 | -0.1602 | 0.089 |
| AgeMissing | 0.0044 | 0.0922 | -0.0922 | 0.047 |
| TicketIsNumeric | 0 | 0.0015 | 0.0015 | 0 |

## 2. Resolution of the Class-3 `FarePerPerson` Q4 Inversion
| FareQuartile | n | median_fare_pp | survival_rate | male_pct | solo_male_pct | shared_ticket_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 (Lowest) | 123 | 5.3 | 0.2846 | 0.5691 | 0.187 | 0.8374 |
| Q2 | 142 | 7.3271 | 0.2887 | 0.6901 | 0.5986 | 0.2676 |
| Q3 | 106 | 7.8958 | 0.2358 | 0.8019 | 0.7075 | 0.0472 |
| Q4 (Highest) | 120 | 8.05 | 0.15 | 0.7833 | 0.675 | 0.2083 |

> **Interpretation:** In Class 3, `Q4 (Highest)` per-person fares (`~£8.05`) are heavily concentrated among **solo adult males** traveling on single-berth tickets, whereas `Q1/Q2` include shared family/group tickets containing women and children — creating an apparent negative fare-survival gradient inside Class 3 driven by demographic composition.

## 3. PCA & Unsupervised Passenger Archetypes (Target-Free)
- **PCA Variance Explained (`PC1–PC4`):** `38.6%`, `28.3%`, `13.1%`, `9.5%` (cumulative `89.5%`). PCA reveals a primary SES axis (`Pclass`/`Fare`/`HasCabin`) and a secondary group-size axis (`FamilySize`/`TicketGroupSize`), though linear projections cannot isolate discrete categorical interactions like `Sex × Pclass`.

### PCA Component Loadings
| feature | PC1 | PC2 | PC3 | PC4 |
| --- | --- | --- | --- | --- |
| Pclass | 0.55 | -0.137 | 0.049 | 0.109 |
| Sex_female | -0.075 | 0.319 | 0.866 | 0.372 |
| Age_fill | -0.361 | -0.203 | -0.321 | 0.837 |
| LogFarePerPerson | -0.532 | 0.085 | 0.027 | -0.16 |
| FamilySize | 0.153 | 0.628 | -0.241 | 0.128 |
| TicketGroupSize | 0.097 | 0.637 | -0.291 | 0.085 |
| HasCabin_num | -0.496 | 0.175 | -0.004 | -0.317 |

### Cluster Stability Sweep ($k = 2..7$)
| k | kmeans_silhouette | kmeans_bootstrap_ari | gmm_silhouette |
| --- | --- | --- | --- |
| 2 | 0.3967 | 0.9997 | 0.3958 |
| 3 | 0.4256 | 0.9875 | 0.2085 |
| 4 | 0.3803 | 0.9841 | 0.287 |
| 5 | 0.3734 | 0.9752 | 0.1435 |
| 6 | 0.3658 | 0.8475 | 0.2536 |
| 7 | 0.3666 | 0.8765 | 0.3444 |

### Unsupervised Cluster Profiles (`k = 3` K-Means)
| Cluster | n | survival_rate | pct_female | mean_pclass | mean_age | median_fare_pp | mean_family_size | pct_has_cabin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 223 | 0.6502 | 0.4619 | 1.0538 | 37.966 | 29.7 | 1.7578 | 0.8296 |
| 2 | 584 | 0.2979 | 0.2928 | 2.714 | 27.3181 | 7.8958 | 1.4418 | 0.0291 |
| 0 | 84 | 0.2738 | 0.4762 | 2.8214 | 18.0833 | 5.7661 | 5.5119 | 0.0238 |

## 4. Shared-Ticket Network Analysis (`NetworkX` on `train.csv`)
- **Multi-Passenger Ticket Components in Train:** `134` groups covering `344` passengers (`351` co-ticket edges).
- **Outcome Homophily:** **`63.4%`** of shared-ticket groups had unanimous outcomes (all survived or all perished) vs **`42.8%`** under 500 random label permutations ($p = 0.0000$; survival assortativity coefficient = `0.5075`).

| size_in_train | n_groups | mean_survival | unanimous_rate |
| --- | --- | --- | --- |
| 2 | 94 | 0.5745 | 0.6809 |
| 3 | 21 | 0.6984 | 0.4286 |
| 4 | 11 | 0.5 | 0.4545 |
| 5 | 2 | 0 | 1 |
| 6 | 3 | 0 | 1 |
| 7 | 3 | 0.2381 | 0.6667 |

## 5. Feature Engineering Discovery & Exploratory ML Attribution
### Single-Feature 5-Fold CV ROC-AUC Screening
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
| EmbarkedCode | Embarkation port code | -0.1602 | 0.5628 |
| AgeMissing | Binary flag for missing Age | -0.0922 | 0.5379 |
| IsBoy | Title == 'Master' (male child proxy) | 0.0852 | 0.5182 |
| TicketIsNumeric | Whether Ticket contains digits only | 0.0015 | 0.474 |

### Multi-Feature OOF Permutation Importance, Mean |SHAP| & Gini Comparison (`5-Fold GB AUC = 0.8886`)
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

> **Methodological Caution:** Permutation importance measures AUC loss under feature shuffling (breaking correlations, so collinear features split credit), whereas SHAP distributes marginal log-odds contributions additively and Gini split importance favors high-cardinality continuous features (`Age_fill`, `LogFarePerPerson`). None of these importance metrics establish causal impact.

## 6. Generated Figures
- [`08_nonlinear_lowess_and_mi.png`](../figures/08_nonlinear_lowess_and_mi.png)
- [`09_pca_clustering_and_network.png`](../figures/09_pca_clustering_and_network.png)
- [`10_ml_shap_pdp_discovery.png`](../figures/10_ml_shap_pdp_discovery.png)