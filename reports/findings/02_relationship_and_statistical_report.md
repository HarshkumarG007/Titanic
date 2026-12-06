# Stage 3 — Bivariate, Conditional & Formal Statistical Inference Report

## 1. Categorical Associations with Survival (BH-FDR Controlled)
| variable | n | levels | dof | test_used | min_expected_cell | chi2_stat | p_value | cramers_v_corrected | bh_fdr_q | fdr_significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TitleGroup | 891 | 5 | 4 | Chi-square | 8.83 | 288.118 | 0 | 0.565 | 0 | True |
| Sex | 891 | 2 | 1 | Chi-square | 120.53 | 260.717 | 0 | 0.5402 | 0 | True |
| Pclass | 891 | 3 | 2 | Chi-square | 70.63 | 102.889 | 0 | 0.3367 | 0 | True |
| HasCabin | 891 | 2 | 1 | Chi-square | 78.3 | 87.941 | 0 | 0.3125 | 0 | True |
| FamilyGroup | 891 | 3 | 2 | Chi-square | 23.8 | 74.537 | 0 | 0.2855 | 0 | True |
| IsSharedTicket | 891 | 2 | 1 | Chi-square | 157.37 | 55.966 | 0 | 0.2485 | 0 | True |
| Embarked | 889 | 3 | 2 | Chi-square | 29.45 | 26.489 | 0 | 0.1661 | 0 | True |
| IsChild | 891 | 3 | 2 | Chi-square | 26.48 | 17.301 | 0.0002 | 0.1311 | 0.0002 | True |

### Category-Level Proportions & 95% Wilson Confidence Intervals
| variable | category | n_total | n_survived | n_perished | survival_rate | wilson_95_low | wilson_95_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sex | female | 314 | 233 | 81 | 0.742 | 0.6909 | 0.7873 |
| Sex | male | 577 | 109 | 468 | 0.1889 | 0.1591 | 0.2229 |
| Pclass | 1 | 216 | 136 | 80 | 0.6296 | 0.5635 | 0.6912 |
| Pclass | 2 | 184 | 87 | 97 | 0.4728 | 0.402 | 0.5448 |
| Pclass | 3 | 491 | 119 | 372 | 0.2424 | 0.2066 | 0.2822 |
| TitleGroup | Master | 40 | 23 | 17 | 0.575 | 0.422 | 0.7149 |
| TitleGroup | Miss | 185 | 130 | 55 | 0.7027 | 0.6333 | 0.7639 |
| TitleGroup | Mr | 517 | 81 | 436 | 0.1567 | 0.1279 | 0.1905 |
| TitleGroup | Mrs | 126 | 100 | 26 | 0.7937 | 0.7148 | 0.8551 |
| TitleGroup | Officer/Noble | 23 | 8 | 15 | 0.3478 | 0.1881 | 0.5511 |
| HasCabin | Missing Cabin | 687 | 206 | 481 | 0.2999 | 0.2668 | 0.3352 |
| HasCabin | Recorded Cabin | 204 | 136 | 68 | 0.6667 | 0.5994 | 0.7277 |
| Embarked | C | 168 | 93 | 75 | 0.5536 | 0.478 | 0.6267 |
| Embarked | Q | 77 | 30 | 47 | 0.3896 | 0.2884 | 0.5013 |
| Embarked | S | 644 | 217 | 427 | 0.337 | 0.3015 | 0.3743 |
| FamilyGroup | Alone (1) | 537 | 163 | 374 | 0.3035 | 0.2662 | 0.3437 |
| FamilyGroup | Large (5+) | 62 | 10 | 52 | 0.1613 | 0.09 | 0.2721 |
| FamilyGroup | Small (2-4) | 292 | 169 | 123 | 0.5788 | 0.5215 | 0.634 |
| IsSharedTicket | Shared (>1) | 410 | 212 | 198 | 0.5171 | 0.4688 | 0.5651 |
| IsSharedTicket | Solo Ticket (1) | 481 | 130 | 351 | 0.2703 | 0.2325 | 0.3117 |
| IsChild | Age > 12 | 645 | 250 | 395 | 0.3876 | 0.3508 | 0.4258 |
| IsChild | Child (<=12) | 69 | 40 | 29 | 0.5797 | 0.4621 | 0.6889 |
| IsChild | Missing Age | 177 | 52 | 125 | 0.2938 | 0.2316 | 0.3647 |

## 2. Pairwise Odds Ratios, Risk Differences & Stratified Contrasts
| contrast | n_exposed | n_reference | rate_exposed | rate_reference | risk_diff | rd_95_low | rd_95_high | relative_risk | odds_ratio | or_95_low | or_95_high | fisher_p | bh_fdr_q | fdr_significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sex: Female vs Male (All) | 314 | 577 | 0.742 | 0.1889 | 0.5531 | 0.4951 | 0.6111 | 3.928 | 12.351 | 8.9 | 17.139 | 0 | 0 | True |
| Sex: Female vs Male (Class 1) | 94 | 122 | 0.9681 | 0.3689 | 0.5992 | 0.5065 | 0.6919 | 2.625 | 51.904 | 15.517 | 173.62 | 0 | 0 | True |
| Sex: Female vs Male (Class 2) | 76 | 108 | 0.9211 | 0.1574 | 0.7636 | 0.672 | 0.8553 | 5.851 | 62.451 | 23.403 | 166.647 | 0 | 0 | True |
| Sex: Female vs Male (Class 3) | 144 | 347 | 0.5 | 0.1354 | 0.3646 | 0.2753 | 0.4538 | 3.691 | 6.383 | 4.076 | 9.997 | 0 | 0 | True |
| Class: 1 vs 3 (All) | 216 | 491 | 0.6296 | 0.2424 | 0.3873 | 0.3125 | 0.462 | 2.598 | 5.314 | 3.764 | 7.502 | 0 | 0 | True |
| Class: 2 vs 3 (All) | 184 | 491 | 0.4728 | 0.2424 | 0.2305 | 0.149 | 0.312 | 1.951 | 2.804 | 1.965 | 4.001 | 0 | 0 | True |
| Cabin: Recorded vs Missing (All) | 204 | 687 | 0.6667 | 0.2999 | 0.3668 | 0.2936 | 0.44 | 2.223 | 4.67 | 3.345 | 6.52 | 0 | 0 | True |
| Cabin: Recorded vs Missing (Class 1) | 176 | 40 | 0.6648 | 0.475 | 0.1898 | 0.02 | 0.3595 | 1.4 | 2.192 | 1.094 | 4.392 | 0.0299 | 0.0321 | True |
| Embarked: C vs S (Unadjusted) | 168 | 644 | 0.5536 | 0.337 | 0.2166 | 0.133 | 0.3002 | 1.643 | 2.44 | 1.728 | 3.446 | 0 | 0 | True |
| Embarked: C vs S (Class 1 Only) | 85 | 127 | 0.6941 | 0.5827 | 0.1114 | -0.0188 | 0.2416 | 1.191 | 1.625 | 0.909 | 2.905 | 0.1122 | 0.1122 | False |
| Embarked: C vs S (Class 3 Only) | 66 | 353 | 0.3788 | 0.1898 | 0.189 | 0.065 | 0.313 | 1.996 | 2.603 | 1.481 | 4.575 | 0.0012 | 0.0014 | True |
| Family: Small (2-4) vs Alone (1) | 292 | 537 | 0.5788 | 0.3035 | 0.2752 | 0.2065 | 0.3439 | 1.907 | 3.153 | 2.344 | 4.24 | 0 | 0 | True |
| Family: Small (2-4) vs Large (5+) | 292 | 62 | 0.5788 | 0.1613 | 0.4175 | 0.3098 | 0.5251 | 3.588 | 7.145 | 3.493 | 14.613 | 0 | 0 | True |
| Age: Child (<=12) vs >12 (Males Only) | 37 | 416 | 0.5676 | 0.1731 | 0.3945 | 0.2308 | 0.5582 | 3.279 | 6.271 | 3.119 | 12.606 | 0 | 0 | True |
| Age: Child (<=12) vs >12 (Females Only) | 32 | 229 | 0.5938 | 0.7773 | -0.1835 | -0.362 | -0.005 | 0.764 | 0.419 | 0.194 | 0.905 | 0.0294 | 0.0321 | True |

## 3. Continuous Variables vs. Survival (Mann-Whitney U, Welch t, Rank-Biserial r & Bootstrap CIs)
| variable | n_surv1 | n_surv0 | median_surv1 | median_surv0 | med_diff_ci95 | mean_surv1 | mean_surv0 | mean_diff_ci95 | rank_biserial_r | cohens_d | mannwhitney_p | welch_t_p | bh_fdr_q | fdr_significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 290 | 424 | 28 | 28 | [-2.51, 2.00] | 28.344 | 30.626 | [-4.43, -0.05] | -0.0618 | -0.1575 | 0.1605 | 0.0412 | 0.1605 | False |
| Fare | 342 | 549 | 26 | 10.5 | [11.86, 17.06] | 48.395 | 22.118 | [18.87, 33.89] | 0.3842 | 0.5469 | 0 | 0 | 0 | True |
| FarePerPerson | 342 | 549 | 13 | 7.896 | [2.60, 5.10] | 19.508 | 11.463 | [6.15, 9.98] | 0.3261 | 0.6185 | 0 | 0 | 0 | True |
| LogFarePerPerson | 342 | 549 | 2.639 | 2.186 | [0.26, 0.45] | 2.758 | 2.322 | [0.35, 0.53] | 0.3261 | 0.6607 | 0 | 0 | 0 | True |
| FamilySize | 342 | 549 | 2 | 1 | [0.00, 1.00] | 1.939 | 1.883 | [-0.15, 0.25] | 0.1728 | 0.0342 | 0 | 0.5853 | 0 | True |
| SibSp | 342 | 549 | 0 | 0 | [0.00, 0.00] | 0.474 | 0.554 | [-0.21, 0.05] | 0.0863 | -0.0726 | 0.008 | 0.2327 | 0.0092 | True |
| Parch | 342 | 549 | 0 | 0 | [0.00, 0.00] | 0.465 | 0.33 | [0.03, 0.24] | 0.1224 | 0.1682 | 0 | 0.0134 | 0 | True |
| TicketGroupSize | 342 | 549 | 2 | 1 | [1.00, 1.00] | 2.269 | 2.029 | [0.01, 0.46] | 0.2338 | 0.1337 | 0 | 0.0382 | 0 | True |

### Multicollinearity Audit (Variance Inflation Factors — Complete Cases)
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

## 4. Confounding, Disaggregation & Within-Class Audits
### Embarkation Port Class Composition (`Embarked × Pclass` Row Proportions)
| Embarked | 1 | 2 | 3 |
| --- | --- | --- | --- |
| C | 0.506 | 0.1012 | 0.3929 |
| Q | 0.026 | 0.039 | 0.9351 |
| S | 0.1972 | 0.2547 | 0.5481 |

### Embarkation Survival Stratified by `Pclass`
| Embarked | Pclass | n | survived | survival_rate |
| --- | --- | --- | --- | --- |
| C | 1 | 85 | 59 | 0.6941 |
| C | 2 | 17 | 9 | 0.5294 |
| C | 3 | 66 | 25 | 0.3788 |
| Q | 1 | 2 | 1 | 0.5 |
| Q | 2 | 3 | 2 | 0.6667 |
| Q | 3 | 72 | 27 | 0.375 |
| S | 1 | 127 | 74 | 0.5827 |
| S | 2 | 164 | 76 | 0.4634 |
| S | 3 | 353 | 67 | 0.1898 |

- **Cochran-Mantel-Haenszel (`C` vs `S` controlling for `Pclass`):** Pooled OR = `1.906` (`95% CI (1.306, 2.781)`, $p = 0.0006$; Breslow-Day homogeneity $p = 0.3627$). Compare against the unadjusted `C vs S` odds ratio in Section 2 to quantify how much of Cherbourg's advantage is explained by passenger class composition.

### Within-Class `FarePerPerson` Quartiles vs. Survival
| Pclass | FareQuartile | n | median_fare_pp | survival_rate | within_class_mw_p |
| --- | --- | --- | --- | --- | --- |
| 1 | Q1 (Lowest) | 72 | 26 | 0.5694 | 0.1961 |
| 1 | Q2 | 46 | 28.5 | 0.7391 | 0.1961 |
| 1 | Q3 | 45 | 34.65 | 0.5333 | 0.1961 |
| 1 | Q4 (Highest) | 53 | 45.51 | 0.6981 | 0.1961 |
| 2 | Q1 (Lowest) | 75 | 9.75 | 0.4933 | 0.3747 |
| 2 | Q2 | 17 | 11.5 | 0.5294 | 0.3747 |
| 2 | Q3 | 74 | 13 | 0.4459 | 0.3747 |
| 2 | Q4 (Highest) | 18 | 13.86 | 0.4444 | 0.3747 |
| 3 | Q1 (Lowest) | 123 | 5.3 | 0.2846 | 0.0141 |
| 3 | Q2 | 142 | 7.33 | 0.2887 | 0.0141 |
| 3 | Q3 | 106 | 7.9 | 0.2358 | 0.0141 |
| 3 | Q4 (Highest) | 120 | 8.05 | 0.15 | 0.0141 |

### Family Disaggregation (`SibSp` vs `Parch`) & Three-Way `Pclass × Sex × IsChild`
| SibSp | n | survival_rate |
| --- | --- | --- |
| 0 | 608 | 0.3454 |
| 1 | 209 | 0.5359 |
| 2 | 28 | 0.4643 |
| 3 | 16 | 0.25 |
| 4 | 18 | 0.1667 |
| 5 | 5 | 0 |
| 8 | 7 | 0 |

| Parch | n | survival_rate |
| --- | --- | --- |
| 0 | 678 | 0.3437 |
| 1 | 118 | 0.5508 |
| 2 | 80 | 0.5 |
| 3 | 5 | 0.6 |
| 4 | 4 | 0 |
| 5 | 5 | 0.2 |
| 6 | 1 | 0 |

| Pclass | Sex | IsChild | n | survived | survival_rate |
| --- | --- | --- | --- | --- | --- |
| 1 | female | Child (<=12) | 1 | 0 | 0 |
| 1 | female | Older (>12) | 84 | 82 | 0.9762 |
| 1 | male | Child (<=12) | 3 | 3 | 1 |
| 1 | male | Older (>12) | 98 | 37 | 0.3776 |
| 2 | female | Child (<=12) | 8 | 8 | 1 |
| 2 | female | Older (>12) | 66 | 60 | 0.9091 |
| 2 | male | Child (<=12) | 9 | 9 | 1 |
| 2 | male | Older (>12) | 90 | 6 | 0.0667 |
| 3 | female | Child (<=12) | 23 | 11 | 0.4783 |
| 3 | female | Older (>12) | 79 | 36 | 0.4557 |
| 3 | male | Child (<=12) | 25 | 9 | 0.36 |
| 3 | male | Older (>12) | 228 | 29 | 0.1272 |

## 5. Generated Figures
- [`04_bivariate_forest_and_effects.png`](../figures/04_bivariate_forest_and_effects.png)
- [`05_correlation_and_fare_within_class.png`](../figures/05_correlation_and_fare_within_class.png)
- [`06_mosaic_and_simpsons_paradox.png`](../figures/06_mosaic_and_simpsons_paradox.png)
- [`07_multivariate_interactions_matrix.png`](../figures/07_multivariate_interactions_matrix.png)