"""
Stage 3 — Relationship Investigation: Bivariate, Conditional & Formal Statistical Inference.

Implements Phase 5 (bivariate numeric, categorical, and target associations),
Phase 6A-B (Spearman/Kendall/Pearson correlation, VIF multicollinearity, conditional
subgroups), Phase 7 (hypothesis testing, Cramér's V, Odds Ratios, Rank-Biserial r,
Wilson & bootstrap CIs, Cochran-Mantel-Haenszel stratified tests, Benjamini-Hochberg
FDR control), and Phase 12 confounding / Simpson's paradox audits.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.container import BarContainer
from scipy import stats
from statsmodels.graphics.mosaicplot import mosaic
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.eda.data_quality import (
    COLOR_ACCENT,
    COLOR_DARK,
    COLOR_PERISHED,
    COLOR_PRIMARY,
    COLOR_SURVIVED,
    COLOR_WARN,
    _df_to_markdown,
    _wilson_ci,
)

logging.getLogger("matplotlib.category").setLevel(logging.WARNING)

TITLE_GROUP_MAP = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mrs": "Mrs",
    "Mme": "Mrs",
    "Master": "Master",
}


def prepare_analysis_frame(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Create a read-only analysis copy of train.csv with structural domain descriptors."""
    df = train.copy()
    all_tickets = pd.concat([train["Ticket"], test["Ticket"]], ignore_index=True).value_counts()
    df["TicketGroupSize"] = df["Ticket"].map(all_tickets).astype(int)
    df["IsSharedTicket"] = np.where(df["TicketGroupSize"] > 1, "Shared (>1)", "Solo Ticket (1)")
    df["FarePerPerson"] = df["Fare"] / np.maximum(df["TicketGroupSize"], 1)
    df["LogFarePerPerson"] = np.log1p(np.maximum(df["FarePerPerson"], 0.0))

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["FamilyGroup"] = pd.cut(
        df["FamilySize"], bins=[0, 1, 4, 20], labels=["Alone (1)", "Small (2-4)", "Large (5+)"]
    ).astype(str)

    raw_title = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    df["TitleGroup"] = raw_title.map(TITLE_GROUP_MAP).fillna("Officer/Noble")
    df["HasCabin"] = np.where(df["Cabin"].notna(), "Recorded Cabin", "Missing Cabin")
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[-1, 12, 18, 35, 55, 120],
        labels=["Child (<=12)", "Teen (13-18)", "Young Adult (19-35)", "Adult (36-55)", "Senior (56+)"],
    ).astype(object).fillna("Missing Age")
    df["IsChild"] = np.where(df["Age"].isna(), "Missing Age", np.where(df["Age"] <= 12, "Child (<=12)", "Age > 12"))
    return df


def _cramers_v_bias_corrected(ct: pd.DataFrame) -> float:
    """Compute bias-corrected Cramér's V (Bergsma 2013) for an R x C contingency table."""
    chi2 = float(stats.chi2_contingency(ct)[0])
    n = float(ct.values.sum())
    r, k = ct.shape
    if n <= 1:
        return 0.0
    phi2 = max(0.0, (chi2 / n) - ((k - 1) * (r - 1)) / (n - 1))
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def categorical_survival_inference(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run Chi-square/Fisher tests, Cramér's V, Wilson CIs, and BH-FDR across categorical traits."""
    feature_cols = [
        "Sex",
        "Pclass",
        "TitleGroup",
        "HasCabin",
        "Embarked",
        "FamilyGroup",
        "IsSharedTicket",
        "IsChild",
    ]
    omni_rows = []
    level_rows = []

    for col in feature_cols:
        sub = df[[col, "Survived"]].dropna()
        ct = pd.crosstab(sub[col], sub["Survived"])
        chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
        min_exp = float(expected.min())
        test_used = "Chi-square"
        p_val = float(p_chi)
        if ct.shape == (2, 2) and min_exp < 5.0:
            test_used = "Fisher exact"
            p_val = float(stats.fisher_exact(ct)[1])
        v_corr = _cramers_v_bias_corrected(ct)

        omni_rows.append(
            {
                "variable": col,
                "n": len(sub),
                "levels": ct.shape[0],
                "dof": int(dof),
                "test_used": test_used,
                "min_expected_cell": round(min_exp, 2),
                "chi2_stat": round(float(chi2), 3),
                "p_value": p_val,
                "cramers_v_corrected": round(v_corr, 4),
            }
        )

        for lvl, row_vals in ct.iterrows():
            n_tot = int(row_vals.sum())
            n_surv = int(row_vals.get(1, 0))
            rate = n_surv / n_tot if n_tot else float("nan")
            ci_low, ci_high = _wilson_ci(n_surv, n_tot)
            level_rows.append(
                {
                    "variable": col,
                    "category": str(lvl),
                    "n_total": n_tot,
                    "n_survived": n_surv,
                    "n_perished": int(n_tot - n_surv),
                    "survival_rate": round(rate, 4),
                    "wilson_95_low": round(ci_low, 4),
                    "wilson_95_high": round(ci_high, 4),
                }
            )

    omni_df = pd.DataFrame(omni_rows)
    reject, q_vals, _, _ = multipletests(omni_df["p_value"].values, alpha=0.05, method="fdr_bh")
    omni_df["bh_fdr_q"] = q_vals
    omni_df["fdr_significant"] = reject
    omni_df = omni_df.sort_values("cramers_v_corrected", ascending=False).reset_index(drop=True)

    return {
        "omnibus": omni_df,
        "category_rates": pd.DataFrame(level_rows),
    }


def _odds_ratio_and_risk(
    a_surv: int, a_tot: int, b_surv: int, b_tot: int
) -> dict[str, float]:
    """Compute Odds Ratio (Haldane-Anscombe fallback if zero cell), 95% CI, RD, RR, and Fisher p."""
    a_dead = a_tot - a_surv
    b_dead = b_tot - b_surv
    # Contingency table: group A vs group B, columns [Survived, Perished]
    _, p_fisher = stats.fisher_exact([[a_surv, a_dead], [b_surv, b_dead]])

    corr = 0.5 if min(a_surv, a_dead, b_surv, b_dead) == 0 else 0.0
    a1, a0 = a_surv + corr, a_dead + corr
    b1, b0 = b_surv + corr, b_dead + corr
    or_val = (a1 / a0) / (b1 / b0)
    se_log_or = float(np.sqrt(1.0 / a1 + 1.0 / a0 + 1.0 / b1 + 1.0 / b0))
    log_or = float(np.log(or_val))
    or_low = float(np.exp(log_or - 1.96 * se_log_or))
    or_high = float(np.exp(log_or + 1.96 * se_log_or))

    p_a = a_surv / a_tot
    p_b = b_surv / b_tot
    rd = p_a - p_b
    se_rd = float(np.sqrt(p_a * (1.0 - p_a) / a_tot + p_b * (1.0 - p_b) / b_tot))
    rr = p_a / p_b if p_b > 0 else float("nan")
    return {
        "rate_exposed": round(p_a, 4),
        "rate_reference": round(p_b, 4),
        "risk_diff": round(rd, 4),
        "rd_95_low": round(rd - 1.96 * se_rd, 4),
        "rd_95_high": round(rd + 1.96 * se_rd, 4),
        "relative_risk": round(rr, 3),
        "odds_ratio": round(or_val, 3),
        "or_95_low": round(or_low, 3),
        "or_95_high": round(or_high, 3),
        "log_or": round(log_or, 4),
        "se_log_or": round(se_log_or, 4),
        "fisher_p": float(p_fisher),
    }


def pairwise_effect_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Odds Ratios, Risk Differences, and BH-FDR across key unadjusted & stratified contrasts."""
    contrasts = [
        ("Sex: Female vs Male (All)", df["Sex"] == "female", df["Sex"] == "male"),
        ("Sex: Female vs Male (Class 1)", (df["Sex"] == "female") & (df["Pclass"] == 1), (df["Sex"] == "male") & (df["Pclass"] == 1)),
        ("Sex: Female vs Male (Class 2)", (df["Sex"] == "female") & (df["Pclass"] == 2), (df["Sex"] == "male") & (df["Pclass"] == 2)),
        ("Sex: Female vs Male (Class 3)", (df["Sex"] == "female") & (df["Pclass"] == 3), (df["Sex"] == "male") & (df["Pclass"] == 3)),
        ("Class: 1 vs 3 (All)", df["Pclass"] == 1, df["Pclass"] == 3),
        ("Class: 2 vs 3 (All)", df["Pclass"] == 2, df["Pclass"] == 3),
        ("Cabin: Recorded vs Missing (All)", df["Cabin"].notna(), df["Cabin"].isna()),
        ("Cabin: Recorded vs Missing (Class 1)", df["Cabin"].notna() & (df["Pclass"] == 1), df["Cabin"].isna() & (df["Pclass"] == 1)),
        ("Embarked: C vs S (Unadjusted)", df["Embarked"] == "C", df["Embarked"] == "S"),
        ("Embarked: C vs S (Class 1 Only)", (df["Embarked"] == "C") & (df["Pclass"] == 1), (df["Embarked"] == "S") & (df["Pclass"] == 1)),
        ("Embarked: C vs S (Class 3 Only)", (df["Embarked"] == "C") & (df["Pclass"] == 3), (df["Embarked"] == "S") & (df["Pclass"] == 3)),
        ("Family: Small (2-4) vs Alone (1)", df["FamilyGroup"] == "Small (2-4)", df["FamilyGroup"] == "Alone (1)"),
        ("Family: Small (2-4) vs Large (5+)", df["FamilyGroup"] == "Small (2-4)", df["FamilyGroup"] == "Large (5+)"),
        ("Age: Child (<=12) vs >12 (Males Only)", (df["Sex"] == "male") & (df["Age"] <= 12), (df["Sex"] == "male") & (df["Age"] > 12)),
        ("Age: Child (<=12) vs >12 (Females Only)", (df["Sex"] == "female") & (df["Age"] <= 12), (df["Sex"] == "female") & (df["Age"] > 12)),
    ]

    rows = []
    for label, mask_a, mask_b in contrasts:
        sub_a = df.loc[mask_a, "Survived"]
        sub_b = df.loc[mask_b, "Survived"]
        res = _odds_ratio_and_risk(int(sub_a.sum()), len(sub_a), int(sub_b.sum()), len(sub_b))
        rows.append({"contrast": label, "n_exposed": len(sub_a), "n_reference": len(sub_b), **res})

    out = pd.DataFrame(contrasts_df := rows)
    del contrasts_df
    reject, q_vals, _, _ = multipletests(out["fisher_p"].values, alpha=0.05, method="fdr_bh")
    out["bh_fdr_q"] = q_vals
    out["fdr_significant"] = reject
    return out


def numeric_bivariate_and_correlations(
    df: pd.DataFrame, random_state: int = 42, n_boot: int = 2000
) -> dict[str, Any]:
    """Compute Mann-Whitney U, Welch t-test, Rank-Biserial r, Bootstrap CIs, correlations, and VIF."""
    rng = np.random.default_rng(random_state)
    num_vars = ["Age", "Fare", "FarePerPerson", "LogFarePerPerson", "FamilySize", "SibSp", "Parch", "TicketGroupSize"]

    test_rows = []
    for col in num_vars:
        s1 = df.loc[df["Survived"] == 1, col].dropna().values
        s0 = df.loc[df["Survived"] == 0, col].dropna().values
        n1, n0 = len(s1), len(s0)
        u_stat, p_mw = stats.mannwhitneyu(s1, s0, alternative="two-sided")
        # Rank-biserial correlation: r = 2*U / (n1*n0) - 1 (positive => higher values in Survived=1)
        r_rb = float(2.0 * u_stat / (n1 * n0) - 1.0)
        _t_stat, p_welch = stats.ttest_ind(s1, s0, equal_var=False)
        pooled_sd = float(np.sqrt(((n1 - 1) * np.var(s1, ddof=1) + (n0 - 1) * np.var(s0, ddof=1)) / (n1 + n0 - 2)))
        cohen_d = float((np.mean(s1) - np.mean(s0)) / pooled_sd) if pooled_sd > 0 else 0.0

        # Bootstrap 95% CI for mean difference and median difference
        boot_mean_diffs = np.empty(n_boot)
        boot_med_diffs = np.empty(n_boot)
        for b in range(n_boot):
            b1 = s1[rng.integers(0, n1, size=n1)]
            b0 = s0[rng.integers(0, n0, size=n0)]
            boot_mean_diffs[b] = np.mean(b1) - np.mean(b0)
            boot_med_diffs[b] = np.median(b1) - np.median(b0)

        test_rows.append(
            {
                "variable": col,
                "n_surv1": n1,
                "n_surv0": n0,
                "median_surv1": round(float(np.median(s1)), 3),
                "median_surv0": round(float(np.median(s0)), 3),
                "med_diff_ci95": f"[{np.percentile(boot_med_diffs, 2.5):.2f}, {np.percentile(boot_med_diffs, 97.5):.2f}]",
                "mean_surv1": round(float(np.mean(s1)), 3),
                "mean_surv0": round(float(np.mean(s0)), 3),
                "mean_diff_ci95": f"[{np.percentile(boot_mean_diffs, 2.5):.2f}, {np.percentile(boot_mean_diffs, 97.5):.2f}]",
                "rank_biserial_r": round(r_rb, 4),
                "cohens_d": round(cohen_d, 4),
                "mannwhitney_p": float(p_mw),
                "welch_t_p": float(p_welch),
            }
        )

    biv_num_df = pd.DataFrame(test_rows)
    reject, q_vals, _, _ = multipletests(biv_num_df["mannwhitney_p"].values, alpha=0.05, method="fdr_bh")
    biv_num_df["bh_fdr_q"] = q_vals
    biv_num_df["fdr_significant"] = reject

    # Correlations & VIF
    corr_cols = [
        "Survived", "Pclass", "Age", "Fare", "FarePerPerson",
        "LogFarePerPerson", "SibSp", "Parch", "FamilySize", "TicketGroupSize",
    ]
    corr_df = df[corr_cols].copy()
    corr_df["HasCabin_num"] = (df["Cabin"].notna()).astype(int)
    corr_spearman = corr_df.corr(method="spearman")
    corr_pearson = corr_df.corr(method="pearson")
    corr_kendall = corr_df.corr(method="kendall")

    # VIF on non-missing complete-case feature matrix (excluding target Survived)
    vif_cols = ["Pclass", "Age", "Fare", "FarePerPerson", "SibSp", "Parch", "FamilySize", "TicketGroupSize"]
    vif_X = df[vif_cols].dropna().astype(float)
    vif_X_const = np.column_stack([np.ones(len(vif_X)), vif_X.values])
    vif_rows = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for idx, col in enumerate(vif_cols, start=1):
            try:
                vif_val = float(variance_inflation_factor(vif_X_const, idx))
            except (np.linalg.LinAlgError, ZeroDivisionError, ValueError):
                vif_val = float("inf")
            vif_rows.append({"feature": col, "vif": round(vif_val, 3) if np.isfinite(vif_val) else float("inf")})

    return {
        "numeric_bivariate": biv_num_df,
        "spearman": corr_spearman,
        "pearson": corr_pearson,
        "kendall": corr_kendall,
        "vif": pd.DataFrame(vif_rows),
    }


def simpsons_paradox_and_interactions(df: pd.DataFrame) -> dict[str, Any]:
    """Audit confounding (Embarked vs Pclass, FamilySize vs Sex/Pclass) and within-class Fare effects."""
    # 1. Embarked confounding by Pclass (class composition + CMH stratified test)
    emb_df = df.dropna(subset=["Embarked"]).copy()
    emb_pclass_mix = pd.crosstab(emb_df["Embarked"], emb_df["Pclass"], normalize="index").round(4)
    emb_strat = (
        emb_df.groupby(["Embarked", "Pclass"])["Survived"]
        .agg(n="count", survived="sum", survival_rate="mean")
        .reset_index()
    )
    # CMH test comparing C vs S stratified by Pclass
    cs_df = emb_df[emb_df["Embarked"].isin(["C", "S"])].copy()
    tables_cs = []
    for pclass in sorted(cs_df["Pclass"].unique()):
        sub = cs_df[cs_df["Pclass"] == pclass]
        ct = pd.crosstab(sub["Embarked"], sub["Survived"]).reindex(index=["C", "S"], columns=[1, 0], fill_value=0)
        tables_cs.append(ct.values)
    st_cs = StratifiedTable(tables_cs)
    cmh_res = {
        "cmh_pooled_or_C_vs_S": round(float(st_cs.oddsratio_pooled), 3),
        "cmh_or_ci95": (round(float(st_cs.oddsratio_pooled_confint()[0]), 3), round(float(st_cs.oddsratio_pooled_confint()[1]), 3)),
        "cmh_null_p": float(st_cs.test_null_odds().pvalue),
        "breslow_day_homogeneity_p": float(st_cs.test_equal_odds().pvalue),
    }

    # 2. Within-Pclass FarePerPerson quartiles vs Survival
    fare_within_rows = []
    for pclass in sorted(df["Pclass"].unique()):
        sub = df[df["Pclass"] == pclass].copy()
        sub["FareQuartile"] = pd.qcut(sub["FarePerPerson"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"], duplicates="drop")
        s1 = sub.loc[sub["Survived"] == 1, "FarePerPerson"].values
        s0 = sub.loc[sub["Survived"] == 0, "FarePerPerson"].values
        _, p_mw = stats.mannwhitneyu(s1, s0, alternative="two-sided")
        for q_lbl, grp in sub.groupby("FareQuartile", observed=False):
            fare_within_rows.append(
                {
                    "Pclass": int(pclass),
                    "FareQuartile": str(q_lbl),
                    "n": len(grp),
                    "median_fare_pp": round(float(grp["FarePerPerson"].median()), 2),
                    "survival_rate": round(float(grp["Survived"].mean()), 4),
                    "within_class_mw_p": float(p_mw),
                }
            )

    # 3. FamilySize disaggregation: SibSp vs Parch & FamilyGroup x Pclass / Sex
    sibsp_stats = df.groupby("SibSp")["Survived"].agg(n="count", survival_rate="mean").reset_index()
    parch_stats = df.groupby("Parch")["Survived"].agg(n="count", survival_rate="mean").reset_index()
    fam_sex = df.groupby(["Sex", "FamilyGroup"])["Survived"].agg(n="count", survival_rate="mean").reset_index()
    fam_pclass = df.groupby(["Pclass", "FamilyGroup"])["Survived"].agg(n="count", survival_rate="mean").reset_index()
    sex_pclass_age = (
        df[df["Age"].notna()]
        .assign(IsChild=(df["Age"] <= 12).map({True: "Child (<=12)", False: "Older (>12)"}))
        .groupby(["Pclass", "Sex", "IsChild"])["Survived"]
        .agg(n="count", survived="sum", survival_rate="mean")
        .reset_index()
    )

    return {
        "embarked_pclass_mix": emb_pclass_mix,
        "embarked_stratified": emb_strat,
        "cmh_C_vs_S": cmh_res,
        "fare_within_pclass": pd.DataFrame(fare_within_rows),
        "sibsp_stats": sibsp_stats,
        "parch_stats": parch_stats,
        "fam_sex": fam_sex,
        "fam_pclass": fam_pclass,
        "sex_pclass_age": sex_pclass_age,
    }


def generate_stage3_figures(
    df: pd.DataFrame,
    cat_res: dict[str, pd.DataFrame],
    or_df: pd.DataFrame,
    num_res: dict[str, Any],
    conf_res: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate the four Stage 3 relationship, statistical, and interaction figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 04: Bivariate Effect-Size Ranking (Cramér's V) + Forest Plot of Odds Ratios
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 7.0), gridspec_kw={"width_ratios": [1.0, 1.35]})

    omni = cat_res["omnibus"].sort_values("cramers_v_corrected", ascending=True)
    bar_colors = [COLOR_ACCENT if sig else "#9e9e9e" for sig in omni["fdr_significant"]]
    bars = axes[0].barh(omni["variable"], omni["cramers_v_corrected"], color=bar_colors)
    axes[0].set_xlim(0, max(omni["cramers_v_corrected"]) * 1.28)
    for b, (_, row) in zip(bars, omni.iterrows()):
        axes[0].text(
            row["cramers_v_corrected"] + 0.008,
            b.get_y() + b.get_height() / 2,
            f"V={row['cramers_v_corrected']:.3f} (q={row['bh_fdr_q']:.1e})",
            va="center", fontsize=8.5,
        )
    axes[0].set_xlabel("Bias-Corrected Cramér's V")
    axes[0].set_title("A. Categorical Association Strength\n(Benjamini-Hochberg FDR Adjusted)")

    or_plot = or_df.iloc[::-1].reset_index(drop=True)
    y_idx = np.arange(len(or_plot))
    pt_colors = [COLOR_ACCENT if sig else "#8d99ae" for sig in or_plot["fdr_significant"]]
    axes[1].axvline(1.0, color=COLOR_DARK, ls="--", lw=1.4, label="Null Odds Ratio = 1.0")
    for i, row in or_plot.iterrows():
        axes[1].plot([row["or_95_low"], row["or_95_high"]], [i, i], color=pt_colors[i], lw=2.0)
        axes[1].scatter([row["odds_ratio"]], [i], color=pt_colors[i], s=48, zorder=4)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y_idx)
    axes[1].set_yticklabels(or_plot["contrast"], fontsize=8.5)
    axes[1].set_xlabel("Odds Ratio (Log Scale, 95% CI)")
    axes[1].set_title("B. Survival Odds Ratios: Unadjusted vs Stratified Contrasts\n(Teal = BH-FDR q < 0.05; Gray = Not Significant)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Stage 3 Statistical Inference: Effect Sizes, Uncertainty Intervals & Multiple-Testing Control",
        fontsize=13, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    p4 = figures_dir / "04_bivariate_forest_and_effects.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p4)

    # ------------------------------------------------------------------
    # Figure 05: Spearman Correlation Heatmap + Within-Class FarePerPerson Quartiles
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    corr_sp = num_res["spearman"]
    mask = np.triu(np.ones_like(corr_sp, dtype=bool), k=1)
    sns.heatmap(
        corr_sp, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0,
        vmin=-1, vmax=1, square=True, linewidths=0.4, ax=axes[0],
        cbar_kws={"shrink": 0.78}, annot_kws={"size": 8},
    )
    axes[0].set_title("A. Spearman Rank Correlation Matrix\n(Highlights SibSp/Parch/FamilySize & Fare/Pclass Collinearity)")

    fare_w = conf_res["fare_within_pclass"]
    sns.barplot(
        data=fare_w, x="Pclass", y="survival_rate", hue="FareQuartile",
        ax=axes[1], palette="viridis",
    )
    axes[1].set_ylim(0, 0.92)
    axes[1].set_ylabel("Survival Rate")
    axes[1].set_xlabel("Passenger Class (Pclass)")
    axes[1].set_title("B. Within-Class FarePerPerson Quartiles vs Survival\n(Socioeconomic Gradient Persists Inside Class 1 & 3)")
    axes[1].legend(title="Within-Class Quartile", loc="upper right", fontsize=8, title_fontsize=8.5)
    for container in axes[1].containers:
        if isinstance(container, BarContainer):
            axes[1].bar_label(container, fmt="%.2f", fontsize=7.2, padding=2)

    fig.suptitle(
        "Stage 3 Collinearity & Socioeconomic Granularity: Spearman Correlations & Within-Class Fare",
        fontsize=13, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    p5 = figures_dir / "05_correlation_and_fare_within_class.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p5)

    # ------------------------------------------------------------------
    # Figure 06: Mosaic Plot (Pclass x Sex x Survived) + Embarked Confounding Audit
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.05], wspace=0.30, top=0.80)

    ax0 = fig.add_subplot(gs[0, 0])
    mos_df = df[["Pclass", "Sex", "Survived"]].sort_values(["Pclass", "Sex", "Survived"]).copy()
    mos_df["Class"] = "C" + mos_df["Pclass"].astype(str)
    mos_df["Sex_lbl"] = mos_df["Sex"].str[0].str.upper()
    mos_df["Outcome"] = mos_df["Survived"].map({0: "Dead", 1: "Surv"})

    def _mosaic_props(key: tuple[str, ...]) -> dict[str, Any]:
        return {"color": COLOR_SURVIVED if "Surv" in key else COLOR_PERISHED, "alpha": 0.85}

    mosaic(
        mos_df, ["Class", "Sex_lbl", "Outcome"], ax=ax0,
        properties=_mosaic_props, labelizer=lambda k: "", gap=0.015,
    )
    ax0.set_title("A. Mosaic: Class × Sex × Survived\n(Green=Survived, Red=Perished; Area ~ n)", pad=24)

    ax1 = fig.add_subplot(gs[0, 1])
    mix = conf_res["embarked_pclass_mix"] * 100
    mix.loc[["C", "Q", "S"]].plot(
        kind="bar", stacked=True, ax=ax1, color=[COLOR_SURVIVED, COLOR_PRIMARY, COLOR_WARN], rot=0,
    )
    ax1.set_ylabel("Passenger Class Mix (%)")
    ax1.set_xlabel("Embarkation Port")
    ax1.set_title(
        f"B. Class Mix by Port\n(C={mix.loc['C', 1]:.1f}% Class 1 vs Q={mix.loc['Q', 3]:.1f}% Class 3)"
    )
    ax1.legend(title="Pclass", loc="upper right", fontsize=8)

    ax2 = fig.add_subplot(gs[0, 2])
    emb_s = conf_res["embarked_stratified"]
    cmh = conf_res["cmh_C_vs_S"]
    sns.barplot(
        data=emb_s, x="Pclass", y="survival_rate", hue="Embarked",
        hue_order=["C", "Q", "S"], ax=ax2, palette=[COLOR_ACCENT, COLOR_WARN, COLOR_PRIMARY],
    )
    ax2.set_ylim(0, 0.95)
    ax2.set_ylabel("Survival Rate")
    ax2.set_title(
        f"C. Stratified Port Survival by Pclass\n(CMH C vs S OR={cmh['cmh_pooled_or_C_vs_S']:.2f}, p={cmh['cmh_null_p']:.3f})"
    )
    ax2.legend(title="Port", loc="upper right", fontsize=8)
    for container in ax2.containers:
        if isinstance(container, BarContainer):
            ax2.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    fig.suptitle(
        "Stage 3 Confounding & Proportional Associations: Class × Sex Mosaic & Embarked Stratification",
        fontsize=13, fontweight="bold", y=0.98,
    )
    p6 = figures_dir / "06_mosaic_and_simpsons_paradox.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p6)

    # ------------------------------------------------------------------
    # Figure 07: 2x2 Multivariate Survival Matrices (with Rate & Sample Size n)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))

    def _draw_rate_heatmap(sub_df: pd.DataFrame, row_col: str, col_col: str, ax: plt.Axes, title: str) -> None:
        piv_rate = sub_df.pivot_table(index=row_col, columns=col_col, values="Survived", aggfunc="mean", observed=False)
        piv_cnt = sub_df.pivot_table(index=row_col, columns=col_col, values="Survived", aggfunc="count", observed=False)
        annot = piv_rate.copy().astype(object)
        for r in piv_rate.index:
            for c in piv_rate.columns:
                val = piv_rate.loc[r, c]
                cnt = piv_cnt.loc[r, c]
                annot.loc[r, c] = f"{val:.1%}\n(n={int(cnt)})" if pd.notna(val) and cnt > 0 else "—"
        sns.heatmap(
            piv_rate, annot=annot, fmt="", cmap="RdYlGn", vmin=0.0, vmax=1.0,
            linewidths=0.6, ax=ax, cbar_kws={"label": "Survival Rate"},
        )
        ax.set_title(title, fontsize=11)

    age_valid_df = df[df["Age"].notna()].copy()
    age_valid_df["AgeBand"] = pd.cut(
        age_valid_df["Age"], bins=[0, 12, 18, 35, 55, 100],
        labels=["<=12", "13-18", "19-35", "36-55", "56+"],
    )

    _draw_rate_heatmap(df, "Sex", "Pclass", axes[0, 0], "A. Sex × Pclass Survival Matrix")
    _draw_rate_heatmap(age_valid_df, "Sex", "AgeBand", axes[0, 1], "B. Sex × Age Band Survival Matrix (Observed Age)")
    _draw_rate_heatmap(df, "Pclass", "FamilyGroup", axes[1, 0], "C. Pclass × FamilyGroup Survival Matrix")
    _draw_rate_heatmap(df, "Sex", "FamilyGroup", axes[1, 1], "D. Sex × FamilyGroup Survival Matrix")

    fig.suptitle(
        "Stage 3 Multivariate Interactions: Subgroup Survival Rates & Sample Sizes (Train N = 891)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    p7 = figures_dir / "07_multivariate_interactions_matrix.png"
    fig.savefig(p7, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p7)

    return created


def run_stage3_relationships(project_root: Path | None = None) -> dict[str, Any]:
    """Execute Stage 3 bivariate, conditional, and formal statistical inference."""
    root = project_root or Path(__file__).resolve().parents[2]
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")

    df = prepare_analysis_frame(train, test)
    cat_res = categorical_survival_inference(df)
    or_df = pairwise_effect_sizes(df)
    num_res = numeric_bivariate_and_correlations(df, random_state=42, n_boot=2000)
    conf_res = simpsons_paradox_and_interactions(df)

    figures_dir = root / "reports" / "figures"
    findings_dir = root / "reports" / "findings"
    findings_dir.mkdir(parents=True, exist_ok=True)

    figures = generate_stage3_figures(df, cat_res, or_df, num_res, conf_res, figures_dir)
    report_path = findings_dir / "02_relationship_and_statistical_report.md"
    _write_stage3_report(report_path, cat_res, or_df, num_res, conf_res, figures)

    return {
        "cat_res": cat_res,
        "or_df": or_df,
        "num_res": num_res,
        "conf_res": conf_res,
        "figures": figures,
        "report_path": report_path,
    }


def _write_stage3_report(
    report_path: Path,
    cat_res: dict[str, pd.DataFrame],
    or_df: pd.DataFrame,
    num_res: dict[str, Any],
    conf_res: dict[str, Any],
    figures: list[Path],
) -> None:
    """Write structured Stage 3 bivariate & statistical inference report."""
    cmh = conf_res["cmh_C_vs_S"]
    lines = [
        "# Stage 3 — Bivariate, Conditional & Formal Statistical Inference Report",
        "",
        "## 1. Categorical Associations with Survival (BH-FDR Controlled)",
        _df_to_markdown(cat_res["omnibus"]),
        "",
        "### Category-Level Proportions & 95% Wilson Confidence Intervals",
        _df_to_markdown(cat_res["category_rates"]),
        "",
        "## 2. Pairwise Odds Ratios, Risk Differences & Stratified Contrasts",
        _df_to_markdown(or_df.drop(columns=["log_or", "se_log_or"])),
        "",
        "## 3. Continuous Variables vs. Survival (Mann-Whitney U, Welch t, Rank-Biserial r & Bootstrap CIs)",
        _df_to_markdown(num_res["numeric_bivariate"]),
        "",
        "### Multicollinearity Audit (Variance Inflation Factors — Complete Cases)",
        _df_to_markdown(num_res["vif"]),
        "",
        "## 4. Confounding, Disaggregation & Within-Class Audits",
        "### Embarkation Port Class Composition (`Embarked × Pclass` Row Proportions)",
        _df_to_markdown(conf_res["embarked_pclass_mix"].reset_index()),
        "",
        "### Embarkation Survival Stratified by `Pclass`",
        _df_to_markdown(conf_res["embarked_stratified"]),
        "",
        f"- **Cochran-Mantel-Haenszel (`C` vs `S` controlling for `Pclass`):** Pooled OR = `{cmh['cmh_pooled_or_C_vs_S']}` (`95% CI {cmh['cmh_or_ci95']}`, $p = {cmh['cmh_null_p']:.4f}$; Breslow-Day homogeneity $p = {cmh['breslow_day_homogeneity_p']:.4f}$). Compare against the unadjusted `C vs S` odds ratio in Section 2 to quantify how much of Cherbourg's advantage is explained by passenger class composition.",
        "",
        "### Within-Class `FarePerPerson` Quartiles vs. Survival",
        _df_to_markdown(conf_res["fare_within_pclass"]),
        "",
        "### Family Disaggregation (`SibSp` vs `Parch`) & Three-Way `Pclass × Sex × IsChild`",
        _df_to_markdown(conf_res["sibsp_stats"]),
        "",
        _df_to_markdown(conf_res["parch_stats"]),
        "",
        _df_to_markdown(conf_res["sex_pclass_age"]),
        "",
        "## 5. Generated Figures",
    ]
    for fig_p in figures:
        lines.append(f"- [`{fig_p.name}`](../figures/{fig_p.name})")

    report_path.write_text("\n".join(lines), encoding="utf-8")
