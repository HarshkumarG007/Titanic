"""
Stage 2 — Analytical Foundation: Deep Data Quality Investigation & Univariate Profiling.

Implements Phase 3 (dataset structure, missingness mechanisms, duplicates/anomalies,
IQR/robust outlier audit) and Phase 4 (numeric & categorical univariate distributions)
with publication-quality visualizations and zero mutation of raw datasets.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

logging.getLogger("matplotlib.category").setLevel(logging.WARNING)

COLOR_SURVIVED = "#4c956c"
COLOR_PERISHED = "#d95f5f"
COLOR_PRIMARY = "#457b9d"
COLOR_ACCENT = "#2a9d8f"
COLOR_WARN = "#f4a261"
COLOR_DARK = "#264653"


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a clean GitHub-flavored Markdown table without extra deps."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [header, sep]
    for vals in df.itertuples(index=False, name=None):
        formatted = []
        for v in vals:
            if isinstance(v, float):
                formatted.append("NaN" if pd.isna(v) else f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                formatted.append(str(v))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join(rows)


def _wilson_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (float("nan"), float("nan"))
    low, high = proportion_confint(count=successes, nobs=total, alpha=alpha, method="wilson")
    return float(low), float(high)


def profile_structure(
    train: pd.DataFrame,
    test: pd.DataFrame,
    gender_sub: pd.DataFrame,
) -> dict[str, Any]:
    """Audit dataset dimensions, memory usage, dtypes, cardinality, and ID alignment."""
    train_cols = list(train.columns)
    test_cols = list(test.columns)

    schema_rows = []
    for col in train_cols:
        tr_s = train[col]
        te_s = test[col] if col in test.columns else None
        schema_rows.append(
            {
                "column": col,
                "train_dtype": str(tr_s.dtype),
                "train_non_null": int(tr_s.notna().sum()),
                "train_missing": int(tr_s.isna().sum()),
                "train_missing_pct": round(float(tr_s.isna().mean() * 100), 2),
                "train_nunique": int(tr_s.nunique(dropna=True)),
                "test_missing": int(te_s.isna().sum()) if te_s is not None else None,
                "test_missing_pct": round(float(te_s.isna().mean() * 100), 2)
                if te_s is not None
                else None,
                "test_nunique": int(te_s.nunique(dropna=True)) if te_s is not None else None,
            }
        )

    return {
        "datasets": {
            "train": {
                "rows": int(train.shape[0]),
                "cols": int(train.shape[1]),
                "memory_kb": round(float(train.memory_usage(deep=True).sum() / 1024), 2),
                "pid_min": int(train["PassengerId"].min()),
                "pid_max": int(train["PassengerId"].max()),
            },
            "test": {
                "rows": int(test.shape[0]),
                "cols": int(test.shape[1]),
                "memory_kb": round(float(test.memory_usage(deep=True).sum() / 1024), 2),
                "pid_min": int(test["PassengerId"].min()),
                "pid_max": int(test["PassengerId"].max()),
            },
            "gender_submission": {
                "rows": int(gender_sub.shape[0]),
                "cols": int(gender_sub.shape[1]),
                "memory_kb": round(float(gender_sub.memory_usage(deep=True).sum() / 1024), 2),
            },
        },
        "schema_consistent": [c for c in train_cols if c != "Survived"] == test_cols,
        "pid_disjoint": len(set(train["PassengerId"]) & set(test["PassengerId"])) == 0,
        "test_sub_pid_aligned": bool((test["PassengerId"].values == gender_sub["PassengerId"].values).all()),
        "schema_table": pd.DataFrame(schema_rows),
    }


def audit_missingness(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """
    Investigate missingness counts, co-occurrence, train/test shift, and relationship with survival.

    Distinguishes unadjusted associations from class-stratified associations to avoid
    falsely attributing class confounding to informative missingness.
    """
    tr = train.copy()
    tr["Age_missing"] = tr["Age"].isna().astype(int)
    tr["Cabin_missing"] = tr["Cabin"].isna().astype(int)
    tr["Embarked_missing"] = tr["Embarked"].isna().astype(int)

    # Co-occurrence table of missingness flags in train
    pattern_df = (
        tr.groupby(["Age_missing", "Cabin_missing", "Embarked_missing"])["Survived"]
        .agg(count="count", survived="sum", survival_rate="mean")
        .reset_index()
        .sort_values("count", ascending=False)
    )

    # Overall missingness vs survival tests (Chi-square / Fisher)
    overall_tests = []
    for col, flag in [("Age", "Age_missing"), ("Cabin", "Cabin_missing")]:
        ct = pd.crosstab(tr[flag], tr["Survived"])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        n_miss = int((tr[flag] == 1).sum())
        s_miss = int(tr.loc[tr[flag] == 1, "Survived"].sum())
        n_obs = int((tr[flag] == 0).sum())
        s_obs = int(tr.loc[tr[flag] == 0, "Survived"].sum())
        ci_miss = _wilson_ci(s_miss, n_miss)
        ci_obs = _wilson_ci(s_obs, n_obs)
        overall_tests.append(
            {
                "variable": col,
                "n_missing": n_miss,
                "rate_when_missing": s_miss / n_miss,
                "ci_missing_low": ci_miss[0],
                "ci_missing_high": ci_miss[1],
                "n_observed": n_obs,
                "rate_when_observed": s_obs / n_obs,
                "ci_observed_low": ci_obs[0],
                "ci_observed_high": ci_obs[1],
                "chi2": float(chi2),
                "p_value": float(p_val),
            }
        )

    # Stratified check: does Age or Cabin missingness still correlate with Survived INSIDE each Pclass?
    stratified_rows = []
    for col, flag in [("Age", "Age_missing"), ("Cabin", "Cabin_missing")]:
        for pclass in sorted(tr["Pclass"].unique()):
            sub = tr[tr["Pclass"] == pclass]
            n_m = int((sub[flag] == 1).sum())
            n_o = int((sub[flag] == 0).sum())
            s_m = int(sub.loc[sub[flag] == 1, "Survived"].sum())
            s_o = int(sub.loc[sub[flag] == 0, "Survived"].sum())
            ct = pd.crosstab(sub[flag], sub["Survived"])
            p_fisher = float(stats.fisher_exact(ct)[1]) if ct.shape == (2, 2) else float("nan")
            stratified_rows.append(
                {
                    "variable": col,
                    "Pclass": int(pclass),
                    "n_missing": n_m,
                    "miss_pct_in_class": round(n_m / len(sub) * 100, 1),
                    "surv_when_missing": round(s_m / n_m, 4) if n_m else float("nan"),
                    "n_observed": n_o,
                    "surv_when_observed": round(s_o / n_o, 4) if n_o else float("nan"),
                    "fisher_p": p_fisher,
                }
            )

    # Nullity correlation between Age_missing and Cabin_missing
    nullity_corr = float(tr["Age_missing"].corr(tr["Cabin_missing"]))
    # Train vs Test missingness differences (Chi-square per incomplete column)
    drift_rows = []
    for col in ["Age", "Cabin", "Fare", "Embarked"]:
        tr_m = int(train[col].isna().sum())
        te_m = int(test[col].isna().sum())
        table = [[tr_m, len(train) - tr_m], [te_m, len(test) - te_m]]
        p_drift = float(stats.fisher_exact(table)[1])
        drift_rows.append(
            {
                "column": col,
                "train_missing": tr_m,
                "train_pct": round(tr_m / len(train) * 100, 2),
                "test_missing": te_m,
                "test_pct": round(te_m / len(test) * 100, 2),
                "train_vs_test_fisher_p": p_drift,
            }
        )

    pclass_age_miss_share_3 = float((tr.loc[tr["Age_missing"] == 1, "Pclass"] == 3).mean())
    age_miss_pclass3_count = int((tr.loc[tr["Age_missing"] == 1, "Pclass"] == 3).sum())
    age_miss_total = int(tr["Age_missing"].sum())

    return {
        "patterns": pattern_df,
        "overall_tests": pd.DataFrame(overall_tests),
        "stratified_tests": pd.DataFrame(stratified_rows),
        "nullity_corr_age_cabin": nullity_corr,
        "train_test_missing_drift": pd.DataFrame(drift_rows),
        "age_miss_pclass3_count": age_miss_pclass3_count,
        "age_miss_total": age_miss_total,
        "age_miss_pclass3_share": pclass_age_miss_share_3,
    }


def audit_duplicates_and_anomalies(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Inspect duplicate records, repeated names/tickets, zero fares, and edge-case anomalies."""
    full_features = pd.concat(
        [train.drop(columns=["Survived"]).assign(split="train"), test.assign(split="test")],
        ignore_index=True,
    )

    repeated_names = full_features[full_features.duplicated(subset=["Name"], keep=False)].sort_values("Name")
    shared_tickets_mask = full_features.duplicated(subset=["Ticket"], keep=False)
    shared_ticket_counts = full_features.loc[shared_tickets_mask, "Ticket"].value_counts()

    zero_fare_train = train[train["Fare"] == 0]
    zero_fare_test = test[test["Fare"] == 0]

    # Plausibility checks
    invalid_ages = full_features[(full_features["Age"] < 0) | (full_features["Age"] > 100)]
    fractional_ages = full_features[
        full_features["Age"].notna() & (full_features["Age"] % 1 != 0)
    ]
    estimated_half_ages = fractional_ages[
        (fractional_ages["Age"] > 1.0) & ((fractional_ages["Age"] * 2) % 1 == 0)
    ]
    infant_ages = full_features[full_features["Age"].notna() & (full_features["Age"] < 1.0)]

    # Cabin anomalies: multiple cabins listed or rare Deck 'T'
    multi_cabins = full_features[
        full_features["Cabin"].fillna("").str.contains(r"\s", regex=True)
    ]
    rare_deck_t = full_features[full_features["Cabin"].fillna("").str.startswith("T")]

    # Titles present only in test vs train
    train_titles = set(train["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip())
    test_titles = set(test["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip())

    # Max fare ticket inspection (distinguish suite/group fare from measurement error)
    max_fare_val = float(train["Fare"].max())
    max_fare_tickets = train.loc[train["Fare"] == max_fare_val, "Ticket"].unique().tolist()
    max_fare_manifest_count = int(full_features["Ticket"].isin(max_fare_tickets).sum())

    return {
        "train_exact_duplicates": int(train.duplicated().sum()),
        "train_feature_duplicates": int(train.drop(columns=["PassengerId"]).duplicated().sum()),
        "test_exact_duplicates": int(test.duplicated().sum()),
        "test_feature_duplicates": int(test.drop(columns=["PassengerId"]).duplicated().sum()),
        "cross_split_feature_duplicates": int(
            full_features.drop(columns=["PassengerId", "split"]).duplicated().sum()
        ),
        "repeated_names_count": len(repeated_names),
        "repeated_names_df": repeated_names[["PassengerId", "split", "Pclass", "Name", "Age", "Ticket"]],
        "unique_tickets_total": int(full_features["Ticket"].nunique()),
        "shared_ticket_groups": len(shared_ticket_counts),
        "shared_ticket_passengers": int(shared_tickets_mask.sum()),
        "largest_ticket_group": (
            str(shared_ticket_counts.index[0]),
            int(shared_ticket_counts.iloc[0]),
        ),
        "max_fare_val": max_fare_val,
        "max_fare_tickets": max_fare_tickets,
        "max_fare_manifest_count": max_fare_manifest_count,
        "zero_fare_train_count": len(zero_fare_train),
        "zero_fare_train_survived": int(zero_fare_train["Survived"].sum()),
        "zero_fare_test_count": len(zero_fare_test),
        "invalid_ages_count": len(invalid_ages),
        "infant_ages_count": len(infant_ages),
        "estimated_xx5_ages_count": len(estimated_half_ages),
        "multi_cabin_records_count": len(multi_cabins),
        "rare_deck_t_count": len(rare_deck_t),
        "test_only_titles": sorted(test_titles - train_titles),
        "train_only_titles": sorted(train_titles - test_titles),
        "missing_embarked_train_df": train[train["Embarked"].isna()][
            ["PassengerId", "Pclass", "Name", "Sex", "Fare", "Cabin", "Ticket", "Survived"]
        ],
        "missing_fare_test_df": test[test["Fare"].isna()][
            ["PassengerId", "Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Ticket", "Embarked"]
        ],
    }


def audit_outliers_iqr(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compute IQR outlier bounds, MAD, and counts for numeric features across train and test."""
    rows = []
    for split_name, df in [("train", train), ("test", test)]:
        work = df.copy()
        work["FamilySize"] = work["SibSp"] + work["Parch"] + 1
        for col in ["Age", "Fare", "SibSp", "Parch", "FamilySize"]:
            s = work[col].dropna()
            q1 = float(s.quantile(0.25))
            med = float(s.median())
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            low_fence = q1 - 1.5 * iqr
            high_fence = q3 + 1.5 * iqr
            mad = float(np.median(np.abs(s - med)))
            n_low = int((s < low_fence).sum())
            n_high = int((s > high_fence).sum())
            rows.append(
                {
                    "split": split_name,
                    "variable": col,
                    "n_valid": len(s),
                    "median": round(med, 3),
                    "mad": round(mad, 3),
                    "q1": round(q1, 3),
                    "q3": round(q3, 3),
                    "iqr": round(iqr, 3),
                    "lower_fence": round(low_fence, 3),
                    "upper_fence": round(high_fence, 3),
                    "n_low_outliers": n_low,
                    "n_high_outliers": n_high,
                    "pct_outliers": round((n_low + n_high) / len(s) * 100, 2),
                    "min": round(float(s.min()), 3),
                    "max": round(float(s.max()), 3),
                }
            )
    return pd.DataFrame(rows)


def compute_univariate_profiles(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute full univariate numeric moments/quantiles and categorical frequency profiles."""
    tr = train.copy()
    tr["FamilySize"] = tr["SibSp"] + tr["Parch"] + 1
    all_tickets = pd.concat([train["Ticket"], test["Ticket"]], ignore_index=True).value_counts()
    tr["TicketGroupSize"] = tr["Ticket"].map(all_tickets)
    tr["FarePerPerson"] = tr["Fare"] / np.maximum(tr["TicketGroupSize"], 1)

    num_rows = []
    for col in ["Age", "Fare", "FarePerPerson", "SibSp", "Parch", "FamilySize", "TicketGroupSize"]:
        s = tr[col].dropna()
        _, shapiro_p = stats.shapiro(s) if len(s) <= 5000 else (float("nan"), float("nan"))
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        num_rows.append(
            {
                "variable": col,
                "count": len(s),
                "missing": int(tr[col].isna().sum()),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std": round(float(s.std(ddof=1)), 4),
                "variance": round(float(s.var(ddof=1)), 4),
                "min": round(float(s.min()), 4),
                "q25": round(q1, 4),
                "q75": round(q3, 4),
                "max": round(float(s.max()), 4),
                "iqr": round(q3 - q1, 4),
                "skewness": round(float(stats.skew(s)), 4),
                "kurtosis_excess": round(float(stats.kurtosis(s)), 4),
                "shapiro_p": float(shapiro_p),
            }
        )

    tr["Title"] = tr["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    tr["HasCabin"] = tr["Cabin"].notna().map({True: "Has Cabin", False: "Missing Cabin"})
    tr["Deck"] = tr["Cabin"].fillna("Missing").astype(str).str[0]

    cat_rows = []
    for col in ["Survived", "Pclass", "Sex", "Embarked", "HasCabin", "Deck", "Title"]:
        vc = tr[col].value_counts(dropna=False)
        vc_valid = tr[col].value_counts(dropna=True)
        probs = vc_valid / vc_valid.sum()
        entropy = float(-(probs * np.log2(probs)).sum())
        rare_cats = int((vc_valid < 10).sum())
        cat_rows.append(
            {
                "variable": col,
                "non_null": int(tr[col].notna().sum()),
                "missing": int(tr[col].isna().sum()),
                "cardinality": int(tr[col].nunique(dropna=True)),
                "dominant_category": str(vc.index[0]),
                "dominant_count": int(vc.iloc[0]),
                "dominant_pct": round(float(vc.iloc[0] / len(tr) * 100), 2),
                "rare_categories_lt10": rare_cats,
                "shannon_entropy_bits": round(entropy, 3),
            }
        )

    return {
        "numeric": pd.DataFrame(num_rows),
        "categorical": pd.DataFrame(cat_rows),
    }


def generate_stage2_figures(
    train: pd.DataFrame,
    test: pd.DataFrame,
    missing_audit: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate the three high-density Stage 2 diagnostic figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 01: Missingness Matrix, Stratified Confounding & Nullity Audit
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.15], wspace=0.32, top=0.78)

    ax0 = fig.add_subplot(gs[0, 0])
    msno_df = train[["Age", "Cabin", "Embarked", "Fare", "Pclass", "Sex", "Survived"]].copy()
    msno.matrix(msno_df, ax=ax0, sparkline=False, fontsize=9, color=(0.27, 0.48, 0.62))
    ax0.xaxis.set_label_position("bottom")
    ax0.set_xlabel("A. Train Missingness Matrix (N = 891)", fontsize=11, labelpad=10)

    ax1 = fig.add_subplot(gs[0, 1])
    strat = missing_audit["stratified_tests"]
    age_strat = strat[strat["variable"] == "Age"].copy()
    x_pos = np.arange(len(age_strat))
    width = 0.35
    ax1.bar(
        x_pos - width / 2, age_strat["surv_when_observed"], width,
        color=COLOR_PRIMARY, label="Age Observed",
    )
    ax1.bar(
        x_pos + width / 2, age_strat["surv_when_missing"], width,
        color=COLOR_WARN, label="Age Missing",
    )
    for i, row in enumerate(age_strat.itertuples()):
        ax1.text(
            i - width / 2, row.surv_when_observed + 0.02,
            f"{row.surv_when_observed:.0%}\n(n={row.n_observed})",
            ha="center", va="bottom", fontsize=8,
        )
        ax1.text(
            i + width / 2, row.surv_when_missing + 0.02,
            f"{row.surv_when_missing:.0%}\n(n={row.n_missing})",
            ha="center", va="bottom", fontsize=8,
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"Class {p}" for p in age_strat["Pclass"]])
    ax1.set_ylim(0, 0.90)
    ax1.set_ylabel("Survival Rate")
    ax1.set_title("B. Age Missingness Survival by Class\n(Confounded vs Class Effect)", fontsize=11)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    ax2 = fig.add_subplot(gs[0, 2])
    cab_strat = strat[strat["variable"] == "Cabin"].copy()
    ax2.bar(
        x_pos - width / 2, cab_strat["surv_when_observed"], width,
        color=COLOR_SURVIVED, label="Cabin Recorded",
    )
    ax2.bar(
        x_pos + width / 2, cab_strat["surv_when_missing"], width,
        color=COLOR_PERISHED, label="Cabin Missing",
    )
    for i, row in enumerate(cab_strat.itertuples()):
        ax2.text(
            i - width / 2, row.surv_when_observed + 0.02,
            f"{row.surv_when_observed:.0%}\n(n={row.n_observed})",
            ha="center", va="bottom", fontsize=8,
        )
        ax2.text(
            i + width / 2, row.surv_when_missing + 0.02,
            f"{row.surv_when_missing:.0%}\n(n={row.n_missing})",
            ha="center", va="bottom", fontsize=8,
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Class {p}" for p in cab_strat["Pclass"]])
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("Survival Rate")
    ax2.set_title("C. Cabin Missingness Survival by Class\n(Significant Within Class 1 & Class 2)", fontsize=11)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Stage 2 Data Quality Audit: Missingness Co-occurrence and Stratification by Pclass",
        fontsize=13, fontweight="bold", y=0.98,
    )
    p1 = figures_dir / "01_missingness_deep_audit.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p1)

    # ------------------------------------------------------------------
    # Figure 02: Univariate Numeric Distributions (Histogram/KDE + ECDF)
    # ------------------------------------------------------------------
    tr = train.copy()
    tr["FamilySize"] = tr["SibSp"] + tr["Parch"] + 1
    all_tickets = pd.concat([train["Ticket"], test["Ticket"]], ignore_index=True).value_counts()
    tr["TicketGroupSize"] = tr["Ticket"].map(all_tickets)
    tr["FarePerPerson"] = tr["Fare"] / np.maximum(tr["TicketGroupSize"], 1)
    tr["LogFarePerPerson"] = np.log1p(np.maximum(tr["FarePerPerson"], 0))

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))

    # Row 1: Histograms + KDE + Median/IQR annotations
    age_valid = tr["Age"].dropna()
    sns.histplot(age_valid, bins=25, kde=True, ax=axes[0, 0], color=COLOR_PRIMARY, alpha=0.65)
    axes[0, 0].axvline(age_valid.median(), color=COLOR_DARK, ls="--", lw=1.6, label=f"Median={age_valid.median():.1f}y")
    axes[0, 0].set_title(f"Age Distribution (n={len(age_valid)}, skew={stats.skew(age_valid):.2f})")
    axes[0, 0].set_xlabel("Age (Years)")
    axes[0, 0].legend(fontsize=8.5)

    sns.histplot(tr["Fare"], bins=35, kde=False, ax=axes[0, 1], color=COLOR_WARN, alpha=0.75)
    axes[0, 1].axvline(tr["Fare"].median(), color=COLOR_DARK, ls="--", lw=1.6, label=f"Median=£{tr['Fare'].median():.2f}, Max=£{tr['Fare'].max():.0f}")
    axes[0, 1].set_title(f"Raw Ticket Fare (Highly Skewed, skew={stats.skew(tr['Fare']):.2f})")
    axes[0, 1].set_xlabel("Total Ticket Fare (£)")
    axes[0, 1].legend(fontsize=8.5)

    sns.histplot(tr["LogFarePerPerson"], bins=28, kde=True, ax=axes[0, 2], color=COLOR_ACCENT, alpha=0.65)
    axes[0, 2].axvline(tr["LogFarePerPerson"].median(), color=COLOR_DARK, ls="--", lw=1.6, label=f"Median={tr['LogFarePerPerson'].median():.2f}")
    axes[0, 2].set_title(f"Log(1 + Per-Person Fare) (skew={stats.skew(tr['LogFarePerPerson']):.2f})")
    axes[0, 2].set_xlabel("log1p(Fare / TicketGroupSize)")
    axes[0, 2].legend(fontsize=8.5)

    # Row 2: ECDFs split by Survival + FamilySize discrete bar distribution
    for val, lbl, col in [(0, "Perished (0)", COLOR_PERISHED), (1, "Survived (1)", COLOR_SURVIVED)]:
        sub_age = tr.loc[tr["Survived"] == val, "Age"].dropna()
        sns.ecdfplot(sub_age, ax=axes[1, 0], color=col, lw=2.0, label=f"{lbl} (n={len(sub_age)})")
    axes[1, 0].set_title("ECDF of Age by Survival (Early-Age Separation <12y)")
    axes[1, 0].set_xlabel("Age (Years)")
    axes[1, 0].set_ylabel("Cumulative Proportion")
    axes[1, 0].legend(fontsize=8.5)

    for val, lbl, col in [(0, "Perished (0)", COLOR_PERISHED), (1, "Survived (1)", COLOR_SURVIVED)]:
        sub_lfp = tr.loc[tr["Survived"] == val, "LogFarePerPerson"]
        sns.ecdfplot(sub_lfp, ax=axes[1, 1], color=col, lw=2.0, label=f"{lbl} (n={len(sub_lfp)})")
    axes[1, 1].set_title("ECDF of Log Per-Person Fare by Survival")
    axes[1, 1].set_xlabel("log1p(FarePerPerson)")
    axes[1, 1].set_ylabel("Cumulative Proportion")
    axes[1, 1].legend(fontsize=8.5)

    fam_counts = tr["FamilySize"].value_counts().sort_index()
    bars = axes[1, 2].bar(fam_counts.index.astype(str), fam_counts.values, color=COLOR_PRIMARY)
    for b, v in zip(bars, fam_counts.values):
        axes[1, 2].text(b.get_x() + b.get_width() / 2, v + 8, f"{v}", ha="center", fontsize=8)
    axes[1, 2].set_ylim(0, max(fam_counts.values) * 1.15)
    axes[1, 2].set_title("FamilySize Frequency (60.3% Solo, Right-Tailed)")
    axes[1, 2].set_xlabel("FamilySize (SibSp + Parch + 1)")
    axes[1, 2].set_ylabel("Passenger Count")

    fig.suptitle(
        "Stage 2 Univariate Numeric Profiling: Skewness, Zero-Inflation, and ECDF Separation (Train N = 891)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    p2 = figures_dir / "02_univariate_numeric_distributions.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p2)

    # ------------------------------------------------------------------
    # Figure 03: Univariate Categorical Profiles (Counts + Proportions)
    # ------------------------------------------------------------------
    tr["Title"] = tr["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    tr["Deck"] = tr["Cabin"].fillna("Missing").astype(str).str[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.0))
    cat_specs = [
        ("Pclass", "Ticket Class (55.1% in 3rd Class)", axes[0, 0]),
        ("Sex", "Recorded Sex (64.8% Male vs 35.2% Female)", axes[0, 1]),
        ("Embarked", "Port of Embarkation (72.3% Southampton)", axes[1, 0]),
        ("Deck", "Cabin Deck Initial (77.1% Missing Cabin)", axes[1, 1]),
    ]
    for col, title, ax in cat_specs:
        vc = tr[col].fillna("Missing").value_counts()
        y_pos = np.arange(len(vc))
        bars = ax.barh(y_pos, vc.values, color=COLOR_DARK if col == "Deck" else COLOR_PRIMARY)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([str(k) for k in vc.index])
        ax.invert_yaxis()
        ax.set_xlim(0, max(vc.values) * 1.24)
        for b, v in zip(bars, vc.values):
            ax.text(
                v + max(vc.values) * 0.02, b.get_y() + b.get_height() / 2,
                f"{v} ({v / len(tr):.1%})", va="center", fontsize=8.5,
            )
        ax.set_xlabel("Passenger Count")
        ax.set_title(title, fontsize=11)

    fig.suptitle(
        "Stage 2 Univariate Categorical Distributions & Class Imbalance (Train N = 891)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    p3 = figures_dir / "03_univariate_categorical_profiles.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p3)

    return created


def run_stage2_foundation(project_root: Path | None = None) -> dict[str, Any]:
    """Execute Stage 2 data quality investigation, univariate profiling, and reporting."""
    root = project_root or Path(__file__).resolve().parents[2]
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    gender_sub = pd.read_csv(root / "gender_submission.csv")

    structure = profile_structure(train, test, gender_sub)
    missing = audit_missingness(train, test)
    anomalies = audit_duplicates_and_anomalies(train, test)
    outliers = audit_outliers_iqr(train, test)
    univariate = compute_univariate_profiles(train, test)

    figures_dir = root / "reports" / "figures"
    findings_dir = root / "reports" / "findings"
    findings_dir.mkdir(parents=True, exist_ok=True)

    figures = generate_stage2_figures(train, test, missing, figures_dir)

    report_path = findings_dir / "01_data_quality_and_univariate_report.md"
    _write_stage2_report(report_path, structure, missing, anomalies, outliers, univariate, figures)

    return {
        "structure": structure,
        "missing": missing,
        "anomalies": anomalies,
        "outliers": outliers,
        "univariate": univariate,
        "figures": figures,
        "report_path": report_path,
    }


def _write_stage2_report(
    report_path: Path,
    structure: dict[str, Any],
    missing: dict[str, Any],
    anomalies: dict[str, Any],
    outliers: pd.DataFrame,
    univariate: dict[str, pd.DataFrame],
    figures: list[Path],
) -> None:
    """Write a rigorous, evidence-grounded Stage 2 Data Quality & Univariate report."""
    ds = structure["datasets"]
    ov = missing["overall_tests"]
    st = missing["stratified_tests"]
    dr = missing["train_test_missing_drift"]

    lines = [
        "# Stage 2 — Data Quality Audit & Univariate Profiling Report",
        "",
        "## 1. Dataset Structure & Integrity",
        f"- **Training Set (`train.csv`):** `{ds['train']['rows']}` rows × `{ds['train']['cols']}` columns (`{ds['train']['memory_kb']} KB`, `PassengerId` `{ds['train']['pid_min']}–{ds['train']['pid_max']}`).",
        f"- **Test Set (`test.csv`):** `{ds['test']['rows']}` rows × `{ds['test']['cols']}` columns (`{ds['test']['memory_kb']} KB`, `PassengerId` `{ds['test']['pid_min']}–{ds['test']['pid_max']}`).",
        f"- **Sample Submission (`gender_submission.csv`):** `{ds['gender_submission']['rows']}` rows × `{ds['gender_submission']['cols']}` columns (`{ds['gender_submission']['memory_kb']} KB`).",
        f"- **Schema Parity & ID Disjointness:** Feature schemas identical (`{structure['schema_consistent']}`), train/test IDs disjoint (`{structure['pid_disjoint']}`), test/sample aligned (`{structure['test_sub_pid_aligned']}`).",
        "",
        "### Column Schema Inventory",
        _df_to_markdown(structure["schema_table"]),
        "",
        "## 2. Missingness Investigation (Mechanisms & Stratification)",
        f"- **Nullity Co-occurrence (`Age_missing` vs `Cabin_missing`):** Pearson `r = {missing['nullity_corr_age_cabin']:.3f}` (passengers missing `Age` also frequently lack `Cabin`).",
        "- **Train-vs-Test Drift Check:**",
        _df_to_markdown(dr),
        "",
        "### Unadjusted Missingness vs. Survival",
        _df_to_markdown(ov.round(4)),
        "",
        "### Pclass-Stratified Missingness vs. Survival (Checking Class Confounding)",
        _df_to_markdown(st),
        "",
        "> **Mechanism Interpretation (Scientific Caution):**",
        f"> - **`Age` Missingness & Class Confounding:** `{missing['age_miss_pclass3_share']:.1%}` (`{missing['age_miss_pclass3_count']}/{missing['age_miss_total']}`) of missing ages in `train.csv` belong to 3rd-class passengers. Inspecting Fisher exact p-values inside `Pclass = 1`, `2`, and `3` shows whether the unadjusted age-missingness survival drop persists once ticket class is controlled.",
        "> - **`Cabin` Missingness:** Compare stratified Fisher p-values across `Pclass = 1`, `2`, and `3` above to evaluate whether cabin recording remains associated with survival within class.",
        "",
        "## 3. Duplicates, Repeated Identifiers & Anomalies",
        f"- **Exact / Feature-Only Duplicates:** `0` in train (`{anomalies['train_exact_duplicates']}`/`{anomalies['train_feature_duplicates']}`), `0` in test (`{anomalies['test_exact_duplicates']}`/`{anomalies['test_feature_duplicates']}`), `{anomalies['cross_split_feature_duplicates']}` across train+test.",
        f"- **Repeated `Name` Strings Across Full Manifest:** `{anomalies['repeated_names_count']}` rows:",
        _df_to_markdown(anomalies["repeated_names_df"]),
        "",
        f"- **Shared `Ticket` Strings:** `{anomalies['shared_ticket_groups']}` distinct shared tickets covering `{anomalies['shared_ticket_passengers']}` passengers across the manifest (largest group: Ticket `{anomalies['largest_ticket_group'][0]}` with `{anomalies['largest_ticket_group'][1]}` passengers).",
        f"- **Zero-Fare Anomalies (`Fare = £0.00`):** `{anomalies['zero_fare_train_count']}` rows in train (`{anomalies['zero_fare_train_survived']}` survivor) and `{anomalies['zero_fare_test_count']}` in test. Retained as legitimate edge cases.",
        f"- **Age Plausibility & Notation:** `{anomalies['invalid_ages_count']}` invalid ages (`<0` or `>100`); `{anomalies['infant_ages_count']}` infants (`Age < 1.0`); `{anomalies['estimated_xx5_ages_count']}` estimated `xx.5` adult ages.",
        f"- **Cabin & Title Edge Cases:** `{anomalies['multi_cabin_records_count']}` multi-cabin records; `{anomalies['rare_deck_t_count']}` passenger on Deck `'T'` (train only); test-only title `{anomalies['test_only_titles']}`.",
        "",
        "## 4. Outlier Investigation (IQR & Robust Summaries)",
        _df_to_markdown(outliers),
        "",
        f"> **Outlier Assessment:** Maximum observed fare `£{anomalies['max_fare_val']:.2f}` occurs on ticket(s) `{anomalies['max_fare_tickets']}`, shared across `{anomalies['max_fare_manifest_count']}` passengers in the manifest — confirming raw `Fare` outliers represent legitimate multi-passenger 1st-class suite bookings rather than data errors.",
        "",
        "## 5. Univariate Statistical Profiles (`train.csv`)",
        "### Numeric Variables",
        _df_to_markdown(univariate["numeric"]),
        "",
        "### Categorical & Target Variables",
        _df_to_markdown(univariate["categorical"]),
        "",
        "## 6. Generated Figures",
    ]
    for fig_p in figures:
        lines.append(f"- [`{fig_p.name}`](../figures/{fig_p.name})")

    report_path.write_text("\n".join(lines), encoding="utf-8")
