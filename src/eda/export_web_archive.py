"""
Authoritative Python-to-JSON compiler for the Atlantic Archive editorial experience.

Consumes read-only `train.csv` and `test.csv` plus verified Stage 2-4 analytical modules
to produce a schema-versioned JSON payload (`atlantic_archive_v1.json`) consumed by `web/`.
Strict invariant: test.csv labels remain unobserved and are never mixed into survival rates.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.contingency_tables import StratifiedTable

from src.eda.data_quality import _wilson_ci, audit_missingness
from src.eda.multivariate_discovery import (
    analyze_ticket_network,
    evaluate_feature_candidates_and_ml,
    investigate_nonlinear_and_fare_paradox,
    run_pca_and_clustering,
)
from src.eda.relationship_analysis import (
    TITLE_GROUP_MAP,
    _odds_ratio_and_risk,
    categorical_survival_inference,
    numeric_bivariate_and_correlations,
    pairwise_effect_sizes,
    prepare_analysis_frame,
    simpsons_paradox_and_interactions,
)

ARCHIVE_SCHEMA_VERSION = "2.1.0"


def _summarize_group(df: pd.DataFrame, col: str, order: list[Any] | None = None) -> list[dict[str, Any]]:
    """Summarize exact count, survival proportion, and Wilson 95% CI across categorical levels."""
    total_n = len(df)
    levels = order if order is not None else sorted(df[col].unique().tolist(), key=str)
    rows: list[dict[str, Any]] = []
    for lvl in levels:
        sub = df[df[col] == lvl]
        n = len(sub)
        surv = int(sub["Survived"].sum())
        died = n - surv
        rate = float(surv / n) if n else 0.0
        lo, hi = _wilson_ci(surv, n)
        rows.append(
            {
                "key": str(lvl),
                "label": str(lvl),
                "n": n,
                "share_pct": round(float(n / total_n * 100), 2) if total_n else 0.0,
                "survived": surv,
                "perished": died,
                "survival_rate": round(rate, 6),
                "wilson_low": round(lo, 6) if n else 0.0,
                "wilson_high": round(hi, 6) if n else 0.0,
            }
        )
    return rows


def _build_human_divide(df: pd.DataFrame, or_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Sex x Pclass & Sex x Pclass x Child cells plus claim verification ledger."""
    cells: list[dict[str, Any]] = []
    for pclass in [1, 2, 3]:
        for sex in ["female", "male"]:
            sub = df[(df["Pclass"] == pclass) & (df["Sex"] == sex)]
            n = len(sub)
            surv = int(sub["Survived"].sum())
            lo, hi = _wilson_ci(surv, n)
            cells.append(
                {
                    "pclass": pclass,
                    "sex": sex,
                    "label": f"{sex.title()} · P{pclass}",
                    "n": n,
                    "survived": surv,
                    "perished": n - surv,
                    "survival_rate": round(float(surv / n), 4) if n else 0.0,
                    "wilson_low": round(lo, 4),
                    "wilson_high": round(hi, 4),
                }
            )

    within_class_ors: list[dict[str, Any]] = []
    for substr, lbl in [
        ("Female vs Male (Class 1)", "1st Class"),
        ("Female vs Male (Class 2)", "2nd Class"),
        ("Female vs Male (Class 3)", "3rd Class"),
    ]:
        r = or_df.loc[or_df["contrast"].str.contains(substr, regex=False)].iloc[0]
        within_class_ors.append(
            {
                "stratum": lbl,
                "odds_ratio": float(r["odds_ratio"]),
                "or_ci95": [float(r["or_95_low"]), float(r["or_95_high"])],
                "risk_diff_pp": round(float(r["risk_diff"] * 100), 1),
                "fisher_p": float(r["fisher_p"]),
                "bh_fdr_q": float(r["bh_fdr_q"]),
            }
        )

    return {
        "cells": cells,
        "within_class_ors": within_class_ors,
        "claim_verification": {
            "claim": "Survival disparities across recorded sex hold inside every class, yet attenuate sharply in 3rd Class.",
            "falsification_attempt": "Stratified Female vs. Male odds ratios within each passenger class separately to test whether the gap was merely an artifact of 1st-class female share.",
            "verdict": "Confirmed Under Scrutiny",
            "denominator": "n=891 labeled training rows (P1 F=94/M=122, P2 F=76/M=108, P3 F=144/M=347)",
            "effect_size": "Female vs. Male OR: 51.90 (P1), 62.45 (P2), compressing to 6.38 (P3)",
            "uncertainty": "95% Wilson CIs separate cleanly inside every class (P3 Female 41.9%–58.1% vs. P3 Male 10.3%–17.6%).",
            "statistical_test": "Fisher exact BH-FDR q < 1e-13 across all three classes",
            "confounding_note": "In Class 3, half of recorded females perished (72/144), showing class environment heavily modified sex-linked protection.",
            "plain_interpretation": "Neither sex nor class operated alone: being female in 1st or 2nd Class corresponded to 92%–97% recorded survival, whereas Class-3 women faced half odds.",
        },
    }


def _build_age_paradox(
    df: pd.DataFrame,
    conf_res: dict[str, Any],
    num_biv: pd.DataFrame,
    nl_res: dict[str, Any],
) -> dict[str, Any]:
    """Compute LOWESS(it=0) smoothed age curves and child/adult life-stage stratifications."""
    obs = df[df["Age"].notna()].copy()
    grid_ages = np.linspace(1.0, 68.0, 24)

    curves: list[dict[str, Any]] = []
    curve_defs: list[tuple[str, str, str, int | str]] = [
        ("sex_female", "All Females (Observed)", "female", "all"),
        ("sex_male", "All Males (Observed)", "male", "all"),
        ("female_1", "Female · 1st Class", "female", 1),
        ("female_2", "Female · 2nd Class", "female", 2),
        ("female_3", "Female · 3rd Class", "female", 3),
        ("male_1", "Male · 1st Class", "male", 1),
        ("male_2", "Male · 2nd Class", "male", 2),
        ("male_3", "Male · 3rd Class", "male", 3),
    ]
    for cid, clabel, sex, pclass in curve_defs:
        if pclass == "all":
            sub = obs[obs["Sex"] == sex].sort_values("Age")
        else:
            sub = obs[(obs["Sex"] == sex) & (obs["Pclass"] == pclass)].sort_values("Age")
        sm = lowess(sub["Survived"].values, sub["Age"].values, frac=0.60, it=0, return_sorted=True)
        # Deduplicate x values before monotonic interpolation onto shared display grid
        sm_df = pd.DataFrame({"x": sm[:, 0], "y": np.clip(sm[:, 1], 0.0, 1.0)}).groupby("x")["y"].mean()
        min_a, max_a = float(sub["Age"].min()), float(sub["Age"].max())
        pts = []
        for ag in grid_ages:
            if min_a <= ag <= max_a:
                val = float(np.interp(ag, sm_df.index.values, sm_df.values))
                pts.append({"age": round(float(ag), 1), "prob": round(val, 4)})
        curves.append({"id": cid, "label": clabel, "sex": sex, "pclass": pclass, "n": len(sub), "points": pts})

    spa = conf_res["sex_pclass_age"]
    strata: list[dict[str, Any]] = []
    for r in spa.itertuples(index=False):
        n_r = int(r.n)
        s_r = int(r.survived)
        lo, hi = _wilson_ci(s_r, n_r)
        strata.append(
            {
                "pclass": int(r.Pclass),
                "sex": str(r.Sex),
                "age_band": str(r.IsChild),
                "n": n_r,
                "survived": s_r,
                "survival_rate": round(float(r.survival_rate), 4),
                "wilson_low": round(lo, 4),
                "wilson_high": round(hi, 4),
            }
        )

    sp_obs = abs(float(stats.spearmanr(obs["Age"].values, obs["Survived"].values).statistic))
    mi_obs = float(
        mutual_info_classif(obs[["Age"]].values, obs["Survived"].values, discrete_features=[False], random_state=42)[0]
    )
    boys_all = obs[(obs["Sex"] == "male") & (obs["Age"] <= 12)]
    men_all = obs[(obs["Sex"] == "male") & (obs["Age"] > 12)]
    p_boys_all = float(
        stats.fisher_exact(
            [
                [int(boys_all["Survived"].sum()), len(boys_all) - int(boys_all["Survived"].sum())],
                [int(men_all["Survived"].sum()), len(men_all) - int(men_all["Survived"].sum())],
            ]
        )[1]
    )
    boys_c2 = obs[(obs["Sex"] == "male") & (obs["Pclass"] == 2) & (obs["Age"] <= 12)]
    men_c2 = obs[(obs["Sex"] == "male") & (obs["Pclass"] == 2) & (obs["Age"] > 12)]
    p_boys_c2 = float(
        stats.fisher_exact(
            [
                [int(boys_c2["Survived"].sum()), len(boys_c2) - int(boys_c2["Survived"].sum())],
                [int(men_c2["Survived"].sum()), len(men_c2) - int(men_c2["Survived"].sum())],
            ]
        )[1]
    )

    return {
        "global_mw_p": float(num_biv.loc["Age", "mannwhitney_p"]),
        "global_rank_biserial": float(num_biv.loc["Age", "rank_biserial_r"]),
        "age_mutual_info": round(mi_obs, 4),
        "age_abs_spearman": round(sp_obs, 4),
        "observed_n": len(obs),
        "missing_n": len(df) - len(obs),
        "lowess_curves": curves,
        "child_vs_older_strata": strata,
        "claim_verification": {
            "claim": "Global Age tests hide strong conditional child survival for boys (<=12), while apparent girl disadvantage is a Class-3 composition artifact.",
            "falsification_attempt": "Evaluated overall Age linearity strictly on n=714 observed rows (MW p=0.1605), then stratified Child <=12 vs >12 jointly by Sex and Pclass.",
            "verdict": "Confirmed Under Scrutiny",
            "denominator": "n=714 observed Age rows (177 omitted Age rows analyzed separately in Chapter 09; Mutual Information computed strictly on n=714 without Pclass×Sex median imputation)",
            "effect_size": "2nd-Class boys <=12: 100.0% (9/9) vs. >12 males: 6.7% (6/90); female <=12 unadjusted 59.4% (19/32) vs. >12 77.7% (178/229) disappears within Class 1/2 (8/9)",
            "uncertainty": "Tiny subgroup counts widen child CIs (Class 2 boys 95% CI: 70.1%–100.0%; Class 1 girl <=12 n=1).",
            "statistical_test": f"Global n=714 MW p=0.1605 (|Spearman|={sp_obs:.4f}, MI={mi_obs:.4f}) vs. male child Fisher p={p_boys_all:.2e} (Class 2 p={p_boys_c2:.2e})",
            "confounding_note": "23 of 32 recorded young girls <=12 traveled in 3rd Class (11/23 = 47.8% survival), dragging down the marginal female-child average.",
            "plain_interpretation": "Age matters in sharply nonlinear, class-and-sex-specific ways: young boys received near-universal rescue in 1st and 2nd Class, followed by an abrupt drop by teen years.",
        },
    }


def _build_family_and_networks(
    df: pd.DataFrame,
    net_res: dict[str, Any],
    conf_res: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact FamilySize curves and conditional + unconditional shared-ticket permutation findings."""
    fam_curve: list[dict[str, Any]] = []
    for fsize, grp in df.groupby("FamilySize"):
        n_f = len(grp)
        s_f = int(grp["Survived"].sum())
        lo, hi = _wilson_ci(s_f, n_f)
        p3_share = float((grp["Pclass"] == 3).mean())
        fam_curve.append(
            {
                "family_size": int(fsize),
                "n": n_f,
                "survived": s_f,
                "survival_rate": round(float(s_f / n_f), 4),
                "wilson_low": round(lo, 4),
                "wilson_high": round(hi, 4),
                "pclass3_share": round(p3_share, 4),
            }
        )

    fam_pclass = []
    grouped_fp = (
        df.groupby(["Pclass", "FamilyGroup"], observed=False)["Survived"]
        .agg(n="count", survived="sum")
        .reset_index()
    )
    for r in grouped_fp.itertuples(index=False):
        n_fp = int(r.n)
        s_fp = int(r.survived)
        lo, hi = _wilson_ci(s_fp, n_fp)
        fam_pclass.append(
            {
                "pclass": int(r.Pclass),
                "family_group": str(r.FamilyGroup),
                "n": n_fp,
                "survival_rate": round(float(s_fp / n_fp), 4) if n_fp else 0.0,
                "wilson_low": round(lo, 4),
                "wilson_high": round(hi, 4),
            }
        )

    # Conditional permutation test strictly within (Pclass x Sex) strata (1,000 permutations)
    rng = np.random.default_rng(42)
    y_all = df["Survived"].to_numpy(copy=True)
    pid_to_idx = {int(pid): idx for idx, pid in enumerate(df["PassengerId"].values)}
    ticket_groups = [grp for _, grp in df.groupby("Ticket") if len(grp) >= 2]
    grp_idxs = [[pid_to_idx[int(pid)] for pid in grp["PassengerId"].values] for grp in ticket_groups]
    actual_unan = float(np.mean([len(set(y_all[ix])) == 1 for ix in grp_idxs]))
    mixed_sex_groups = int(sum(1 for grp in ticket_groups if grp["Sex"].nunique() > 1))

    strata_idxs = [
        [pid_to_idx[int(pid)] for pid in g["PassengerId"].values]
        for _, g in df.groupby(["Pclass", "Sex"])
    ]
    cond_perms: list[float] = []
    for _ in range(1000):
        yp = y_all.copy()
        for idxs in strata_idxs:
            vals = y_all[idxs].copy()
            rng.shuffle(vals)
            yp[idxs] = vals
        cond_perms.append(float(np.mean([len(set(yp[ix])) == 1 for ix in grp_idxs])))
    cond_mean = round(float(np.mean(cond_perms)), 4)
    cond_p = float(np.mean(np.array(cond_perms) >= actual_unan))

    comp_summary = []
    for r in net_res["component_summary"].itertuples(index=False):
        comp_summary.append(
            {
                "size_in_train": int(r.size_in_train),
                "n_groups": int(r.n_groups),
                "mean_survival": round(float(r.mean_survival), 4),
                "unanimous_rate": round(float(r.unanimous_rate), 4),
            }
        )

    return {
        "family_size_curve": fam_curve,
        "family_by_pclass": fam_pclass,
        "network_metrics": {
            "n_multi_components_train": int(net_res["n_multi_components_train"]),
            "passengers_in_multi_components": int(net_res["passengers_in_multi_components"]),
            "mixed_sex_groups": mixed_sex_groups,
            "actual_unanimous_rate": float(net_res["actual_unanimous_rate"]),
            "random_perm_unanimous_mean": float(net_res["random_perm_unanimous_mean"]),
            "permutation_p": float(net_res["permutation_p"]),
            "stratified_perm_unanimous_mean": cond_mean,
            "stratified_permutation_p": cond_p,
            "survival_assortativity": float(net_res["survival_assortativity"]),
            "component_summary": comp_summary,
        },
        "claim_verification": {
            "claim": "Small kin groups (2–4) show elevated survival vs. large families (5+), while shared-ticket travelers cluster outcomes far above both random and Pclass×Sex-conditioned nulls.",
            "falsification_attempt": "Evaluated FamilyGroup inside Pclass (54/62 Large 5+ rows are in Class 3) and tested 1,000 permutations BOTH unconditionally AND conditioned strictly within Pclass×Sex strata.",
            "verdict": "Partially Confounded",
            "denominator": f"n=891 (FamilyGroup: Alone=537, Small=292, Large=62) · {net_res['n_multi_components_train']} train shared-ticket groups ({net_res['passengers_in_multi_components']} pax; {mixed_sex_groups} mixed-sex)",
            "effect_size": f"Observed ticket unanimous {net_res['actual_unanimous_rate']*100:.1f}% vs. {net_res['random_perm_unanimous_mean']*100:.1f}% unconditional null and {cond_mean*100:.1f}% Pclass×Sex-stratified null (assortativity={net_res['survival_assortativity']:.3f})",
            "uncertainty": "Class-2 Large Family (5+) = 100.0% rests on tiny n=2 (Wilson CI 34.2%–100.0%); 3rd-class share hits 85–100% at size 5+.",
            "statistical_test": f"Unconditional perm p={net_res['permutation_p']:.4f} (500x) & Pclass×Sex conditional perm p={cond_p:.4f} (1,000x); FamilyGroup V=0.285 (q=1.2e-15)",
            "confounding_note": "Exchangeability holds only within Pclass×Sex strata; shared fate reflects physical co-location, group evacuation decisions, or berth deck rather than the paper ticket directly causing survival.",
            "plain_interpretation": "Even after holding Pclass and Sex constant (+17.4 pp above stratified chance), co-travelers tended to survive or perish together—mandating Ticket-grouped CV folds in ML.",
        },
    }


def _build_fare_paradox(
    df: pd.DataFrame,
    conf_res: dict[str, Any],
    nl_res: dict[str, Any],
) -> dict[str, Any]:
    """Compile exact-count within-class FarePerPerson quartiles and Class-3 Q4 inversion diagnostics."""
    within_pclass = []
    for pcls in [1, 2, 3]:
        sub = df[df["Pclass"] == pcls].copy()
        surv_f = sub.loc[sub["Survived"] == 1, "FarePerPerson"].dropna()
        died_f = sub.loc[sub["Survived"] == 0, "FarePerPerson"].dropna()
        mw_p = float(stats.mannwhitneyu(surv_f, died_f, alternative="two-sided").pvalue)
        sub["FareQuartile"] = pd.qcut(
            sub["FarePerPerson"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"], duplicates="drop"
        )
        for q_lbl, qgrp in sub.groupby("FareQuartile", observed=False):
            n_q = len(qgrp)
            s_q = int(qgrp["Survived"].sum())
            lo, hi = _wilson_ci(s_q, n_q)
            within_pclass.append(
                {
                    "pclass": int(pcls),
                    "quartile": str(q_lbl),
                    "n": n_q,
                    "median_fare_pp": round(float(qgrp["FarePerPerson"].median()), 2),
                    "survival_rate": round(float(s_q / n_q), 4) if n_q else 0.0,
                    "wilson_low": round(lo, 4),
                    "wilson_high": round(hi, 4),
                    "within_class_mw_p": mw_p,
                }
            )

    p3 = df[df["Pclass"] == 3].copy()
    p3["FareQuartile"] = pd.qcut(
        p3["FarePerPerson"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"], duplicates="drop"
    )
    p3["IsSoloMale"] = ((p3["Sex"] == "male") & (p3["FamilySize"] == 1)).astype(int)
    p3["IsSharedTicket"] = (p3["TicketGroupSize"] > 1).astype(int)
    c3_res = []
    for q_lbl, qgrp in p3.groupby("FareQuartile", observed=False):
        n_c = len(qgrp)
        s_c = int(qgrp["Survived"].sum())
        lo, hi = _wilson_ci(s_c, n_c)
        c3_res.append(
            {
                "quartile": str(q_lbl),
                "n": n_c,
                "median_fare_pp": round(float(qgrp["FarePerPerson"].median()), 2),
                "survival_rate": round(float(s_c / n_c), 4) if n_c else 0.0,
                "wilson_low": round(lo, 4),
                "wilson_high": round(hi, 4),
                "male_pct": round(float((qgrp["Sex"] == "male").mean()), 4),
                "solo_male_pct": round(float(qgrp["IsSoloMale"].mean()), 4),
                "shared_ticket_pct": round(float(qgrp["IsSharedTicket"].mean()), 4),
            }
        )

    return {
        "raw_fare_skewness": round(float(df["Fare"].skew()), 2),
        "manifest_divisor_note": "FarePerPerson divides total booking Fare by label-free TicketGroupSize counted across the combined 1,309-row competition manifest (so split train/test bookings keep accurate headcount divisors), while quartiles and rates reflect strictly the 891 labeled training rows.",
        "within_pclass_quartiles": within_pclass,
        "class3_inversion": c3_res,
        "claim_verification": {
            "claim": "Inside 3rd Class, paying the highest per-person fare quartile (Q4) predicts lower survival (15.0%) than the lowest quartile (Q1, 28.5%)—reversing raw economic intuition.",
            "falsification_attempt": "Decomposed Class-3 FarePerPerson quartiles by Solo Adult Male share and Shared-Ticket group prevalence.",
            "verdict": "Partially Confounded",
            "denominator": "n=491 3rd-class training records split into per-person fare quartiles using label-free 1,309-row manifest TicketGroupSize (Q1=123, Q2=142, Q3=106, Q4=120)",
            "effect_size": "Q4 median £8.05 (15.0% surv, 67.5% solo adult men) vs. Q1 median £5.30 (28.5% surv, 83.7% shared tickets / 18.7% solo men)",
            "uncertainty": "Q4 95% CI (9.7%–22.5%) vs. Q1 95% CI (21.2%–37.0%).",
            "statistical_test": "Overall 3rd-class FarePerPerson Mann-Whitney p=0.0720 (masked by non-monotonic solo vs. shared mixture)",
            "confounding_note": "Train-only Ticket divisors without test booking co-travelers shift quartiles noticeably (Q4=25.4% vs 15.0%); full label-free manifest party counts expose the solo-male full-fare pricing structure.",
            "plain_interpretation": "Higher steerage per-person prices did not buy safer cabins—single full-price steerage tickets (£7.8–£8.05) were disproportionately bought by solo adult men.",
        },
    }


def _build_hidden_structure(
    df: pd.DataFrame,
    cat_res: dict[str, pd.DataFrame],
    conf_res: dict[str, Any],
    num_res: dict[str, Any],
) -> dict[str, Any]:
    """Compile Simpson's paradox checks (Embarked CMH Pclass & Pclass×Sex, Omnibus V+FDR, VIF singularities)."""
    emb_df = conf_res["embarked_pclass_mix"]
    emb_mix_clean = []
    for emb_code, erow in emb_df.iterrows():
        emb_mix_clean.append(
            {
                "embarked": str(emb_code),
                "pclass1_pct": round(float(erow[1]) * 100, 1),
                "pclass2_pct": round(float(erow[2]) * 100, 1),
                "pclass3_pct": round(float(erow[3]) * 100, 1),
            }
        )

    emb_strat = []
    for r in conf_res["embarked_stratified"].itertuples(index=False):
        n_e = int(r.n)
        s_e = int(r.survived)
        lo, hi = _wilson_ci(s_e, n_e)
        emb_strat.append(
            {
                "embarked": str(r.Embarked),
                "pclass": int(r.Pclass),
                "n": n_e,
                "survived": s_e,
                "survival_rate": round(float(r.survival_rate), 4),
                "wilson_low": round(lo, 4),
                "wilson_high": round(hi, 4),
            }
        )

    # Compute 6-stratum Pclass x Sex CMH check for C vs S
    cs_df = df[df["Embarked"].isin(["C", "S"])].copy()
    tbls_ps = [
        pd.crosstab(
            cs_df[(cs_df["Pclass"] == pc) & (cs_df["Sex"] == sx)]["Embarked"],
            cs_df[(cs_df["Pclass"] == pc) & (cs_df["Sex"] == sx)]["Survived"],
        )
        .reindex(index=["C", "S"], columns=[1, 0], fill_value=0)
        .values
        for pc in [1, 2, 3]
        for sx in ["female", "male"]
    ]
    st_ps = StratifiedTable(tbls_ps)
    ps_lo, ps_hi = st_ps.oddsratio_pooled_confint()

    cmh = conf_res["cmh_C_vs_S"]
    omnibus = [
        {
            "variable": str(r.variable),
            "n": int(r.n),
            "cramers_v": float(r.cramers_v_corrected),
            "p_value": float(r.p_value),
            "bh_fdr_q": float(r.bh_fdr_q),
            "significant": bool(r.fdr_significant),
        }
        for r in cat_res["omnibus"].itertuples(index=False)
    ]

    vifs = [
        {"feature": str(r.feature), "vif": None if not np.isfinite(r.vif) else float(r.vif)}
        for r in num_res["vif"].itertuples(index=False)
    ]

    emb_obs_n = int(df["Embarked"].notna().sum())
    emb_miss_n = int(df["Embarked"].isna().sum())

    return {
        "embarked_observed_n": emb_obs_n,
        "embarked_missing_n": emb_miss_n,
        "cmh_cs_n": len(cs_df),
        "embarked_pclass_mix": emb_mix_clean,
        "embarked_stratified": emb_strat,
        "cmh_C_vs_S": {
            "pooled_or": float(cmh["cmh_pooled_or_C_vs_S"]),
            "or_ci95": [float(cmh["cmh_or_ci95"][0]), float(cmh["cmh_or_ci95"][1])],
            "cmh_p": float(cmh["cmh_null_p"]),
            "breslow_day_p": float(cmh["breslow_day_homogeneity_p"]),
        },
        "cmh_C_vs_S_pclass_sex": {
            "pooled_or": round(float(st_ps.oddsratio_pooled), 3),
            "or_ci95": [round(float(ps_lo), 3), round(float(ps_hi), 3)],
            "cmh_p": float(st_ps.test_null_odds().pvalue),
            "breslow_day_p": float(st_ps.test_equal_odds().pvalue),
        },
        "omnibus_effects": omnibus,
        "vif_table": vifs,
        "claim_verification": {
            "claim": "Unadjusted Cherbourg survival lift (55.4% vs. 33.7% Southampton) is substantially inflated by 1st-class share; inside 1st Class the port gap is non-significant.",
            "falsification_attempt": "Evaluated Cochran-Mantel-Haenszel pooled OR across both 3 Pclass strata and all 6 Pclass×Sex strata (n=812 C vs S; Q=77 and 2 Missing excluded cleanly).",
            "verdict": "Partially Confounded",
            "denominator": f"Marginal port table: n={emb_obs_n} observed Embarked ({emb_miss_n} Missing excluded, both survived); C vs S CMH test: n={len(cs_df)} (C=168 vs S=644)",
            "effect_size": f"Raw OR=2.44 shrinks to Pclass CMH OR={cmh['cmh_pooled_or_C_vs_S']} and Pclass×Sex CMH OR={st_ps.oddsratio_pooled:.3f} (P1 q=0.112 NS vs. P3 OR=2.603 q=0.0014)",
            "uncertainty": f"Pclass×Sex CMH 95% CI: [{ps_lo:.3f}, {ps_hi:.3f}] (Pclass-only CI [{cmh['cmh_or_ci95'][0]}, {cmh['cmh_or_ci95'][1]}]).",
            "statistical_test": f"CMH(Pclass) p={cmh['cmh_null_p']:.4f}; CMH(Pclass×Sex) p={st_ps.test_null_odds().pvalue:.4f}; P1 Fisher BH-FDR q=0.112 (NS)",
            "confounding_note": "50.6% of Cherbourg passengers boarded 1st Class vs. 19.7% at Southampton (Queenstown was 93.5% 3rd Class). Consistent denominators exclude Q and 2 Missing before C-vs-S stratification.",
            "plain_interpretation": "Port of embarkation acts primarily as a class-composition proxy, yet even across 6 Pclass×Sex strata a smaller 3rd-class Cherbourg advantage persists.",
        },
    }


def _build_missing_evidence(
    train: pd.DataFrame,
    test: pd.DataFrame,
    miss_res: dict[str, Any],
) -> dict[str, Any]:
    """Compile exact-count conditional missingness diagnostics without claiming non-rejection proves MAR."""
    strat_rows = []
    for var in ["Age", "Cabin"]:
        for pclass in [1, 2, 3]:
            sub = train[train["Pclass"] == pclass]
            is_miss = sub[var].isna()
            m_df = sub[is_miss]
            o_df = sub[~is_miss]
            n_m, s_m = len(m_df), int(m_df["Survived"].sum())
            n_o, s_o = len(o_df), int(o_df["Survived"].sum())
            lo_m, hi_m = _wilson_ci(s_m, n_m)
            lo_o, hi_o = _wilson_ci(s_o, n_o)
            ct = pd.crosstab(is_miss.astype(int), sub["Survived"]).reindex(index=[1, 0], columns=[1, 0], fill_value=0)
            fisher_p = float(stats.fisher_exact(ct.values)[1])
            strat_rows.append(
                {
                    "variable": var,
                    "pclass": pclass,
                    "n_missing": n_m,
                    "miss_pct_in_class": round(n_m / len(sub) * 100, 1),
                    "surv_when_missing": round(s_m / n_m, 4) if n_m else 0.0,
                    "male_pct_missing": round(float((m_df["Sex"] == "male").mean() * 100), 1) if n_m else 0.0,
                    "ci_missing": [round(lo_m, 4), round(hi_m, 4)],
                    "n_observed": n_o,
                    "surv_when_observed": round(s_o / n_o, 4) if n_o else 0.0,
                    "male_pct_observed": round(float((o_df["Sex"] == "male").mean() * 100), 1) if n_o else 0.0,
                    "ci_observed": [round(lo_o, 4), round(hi_o, 4)],
                    "fisher_p": fisher_p,
                }
            )

    def _cmh_missing(col: str) -> dict[str, Any]:
        tbls = [
            pd.crosstab(
                train[(train["Pclass"] == pc) & (train["Sex"] == sx)][col].isna().astype(int),
                train[(train["Pclass"] == pc) & (train["Sex"] == sx)]["Survived"],
            )
            .reindex(index=[1, 0], columns=[1, 0], fill_value=0)
            .values
            for pc in [1, 2, 3]
            for sx in ["female", "male"]
        ]
        st = StratifiedTable(tbls)
        lo, hi = st.oddsratio_pooled_confint()
        return {
            "pooled_or": round(float(st.oddsratio_pooled), 4),
            "or_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "cmh_p": float(st.test_null_odds().pvalue),
        }

    cmh_age = _cmh_missing("Age")
    cmh_cab = _cmh_missing("Cabin")

    drift_rows = []
    for r in miss_res["train_test_missing_drift"].itertuples(index=False):
        drift_rows.append(
            {
                "column": str(r.column),
                "train_missing": int(r.train_missing),
                "train_pct": float(r.train_pct),
                "test_missing": int(r.test_missing),
                "test_pct": float(r.test_pct),
                "fisher_p": float(r.train_vs_test_fisher_p),
            }
        )

    return {
        "within_class_missingness": strat_rows,
        "cmh_age_pclass_sex": cmh_age,
        "cmh_cabin_pclass_sex": cmh_cab,
        "train_test_drift": drift_rows,
        "test_omissions": {
            "n_test": len(test),
            "n_train": len(train),
            "age_missing_test": int(test["Age"].isna().sum()),
            "cabin_missing_test": int(test["Cabin"].isna().sum()),
            "fare_missing_test": int(test["Fare"].isna().sum()),
        },
        "claim_verification": {
            "claim": "Observed Age missingness correlates with class and sex rather than residual survival inside Pclass×Sex strata (evidence compatible with conditional MAR, not formal proof); Cabin missingness stays tied to lower survival across both Pclass and Sex.",
            "falsification_attempt": "Tested Fisher exact contrasts inside each class, inspected sex imbalance inside Class-1 Age missingness (70.0% male vs. 54.3% observed), and ran 6-stratum Pclass×Sex CMH tests.",
            "verdict": "Partially Confounded",
            "denominator": "n=891 (Age missing=177 [P1=30, P2=11, P3=136]; Cabin missing=687 [P1=40, P2=168, P3=479])",
            "effect_size": f"AgeMissing 6-stratum CMH OR={cmh_age['pooled_or']} (p={cmh_age['cmh_p']:.3f}) vs. CabinMissing CMH OR={cmh_cab['pooled_or']} (p={cmh_cab['cmh_p']:.4f})",
            "uncertainty": "Failing to reject (Age P1 p=0.0654 with -18.9 pp gap; Class 2 n=11 missing Age; Class 3 Cabin n=12 observed) indicates low power—not mathematical proof of randomness.",
            "statistical_test": f"Class-stratified Fisher exact tests + Pclass×Sex 6-stratum CMH (Age p={cmh_age['cmh_p']:.4f}; Cabin p={cmh_cab['cmh_p']:.4f})",
            "confounding_note": "Absence of significance never proves MAR (unmeasured covariates cannot be audited). Class-1 Age missing rows skew 70% male, while post-event survivor documentation likely inflated Cabin completeness.",
            "plain_interpretation": "Within class-and-sex strata, Age omissions are statistically compatible with conditional MAR under low cell power, whereas recorded Cabins carry strong positive survivor-selection signal.",
        },
    }


def _build_evidence_room_and_verdict(
    pca_res: dict[str, Any],
    ml_res: dict[str, Any],
    net_res: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Evidence Room (PCA/ARI, 5-fold GB SHAP) and Final Verdict 3-tier synthesis."""
    clusters = [
        {
            "cluster": int(r.Cluster),
            "n": int(r.n),
            "survival_rate": round(float(r.survival_rate), 4),
            "pct_female": round(float(r.pct_female), 4),
            "mean_pclass": round(float(r.mean_pclass), 2),
            "mean_age": round(float(r.mean_age), 1),
            "median_fare_pp": round(float(r.median_fare_pp), 2),
            "mean_family_size": round(float(r.mean_family_size), 2),
            "pct_has_cabin": round(float(r.pct_has_cabin), 4),
        }
        for r in pca_res["cluster_profiles"].itertuples(index=False)
    ]

    best_k = int(pca_res["best_k"])
    best_stab = pca_res["stability"].loc[pca_res["stability"]["k"] == best_k].iloc[0]

    imp = [
        {
            "feature": str(r.feature),
            "mean_abs_shap": float(r.mean_abs_shap),
            "perm_auc_drop": float(r.perm_auc_drop_mean),
            "perm_auc_std": float(r.perm_auc_drop_std),
            "rf_gini": float(r.rf_gini_importance),
        }
        for r in ml_res["importance_comparison"].itertuples(index=False)
    ]

    evidence_room = {
        "pca_var_4_pct": round(float(sum(pca_res["explained_variance_ratio"]) * 100), 1),
        "best_k": best_k,
        "kmeans_silhouette": float(best_stab["kmeans_silhouette"]),
        "kmeans_bootstrap_ari": float(best_stab["kmeans_bootstrap_ari"]),
        "clusters": clusters,
        "cv5_gb_mean_auc": float(ml_res["cv5_gb_mean_auc"]),
        "importance_comparison": imp,
        "reproducibility_note": (
            "Unsupervised K-Means (fit without Survived across 20 80%-resamples) and exploratory "
            "5-Fold Stratified Gradient Boosting OOF SHAP (random_state=42, without peeking at test labels) "
            "quantify correlational attribution among collinear inputs (using pre-CV Pclass×Sex Age medians and non-grouped CV)—"
            "NOT causal effect sizes or deployment error guarantees."
        ),
    }

    final_verdict = {
        "established": [
            {
                "title": "Recorded Sex & Class Gradient",
                "evidence": "Sex V=0.540 (OR=12.35, P1 F=96.8% vs. P3 M=13.5%), Pclass V=0.337, exploratory OOF |SHAP|=1.267 / 0.311.",
                "interpretation": "Recorded survival probabilities varied most sharply across joint sex-and-class strata rather than any single isolated attribute.",
            },
            {
                "title": "Nonlinear Male Child Rescue & Steep Adult Drop",
                "evidence": "Observed boys <=12 survived at 56.8% overall (100% in 2nd Class, n=9) vs. teen boys 8.8% (n=34) and 2nd-class males >12 years: 6.7% (6/90) (strict adults >18: 7.1%, 6/84).",
                "interpretation": "Global linear Age tests miss sharp life-stage thresholds hidden inside Sex x Pclass interactions; separating males >12 years (6/90, including 6 youths 13–18) from strict adults >18 (6/84) preserves exact subgroup boundaries.",
            },
            {
                "title": "Shared-Ticket Group Outcome Clustering",
                "evidence": f"{net_res['actual_unanimous_rate']*100:.1f}% unanimous across {net_res['n_multi_components_train']} train groups vs. {net_res['random_perm_unanimous_mean']*100:.1f}% unconditional and 46.0% Pclass×Sex-stratified permutation nulls (p<0.001, assortativity={net_res['survival_assortativity']:.3f}).",
                "interpretation": "Co-travelers lived or perished together even above Pclass×Sex expectations, creating CV leakage risk unless validation respects ticket groups.",
            },
        ],
        "plausible_context": [
            {
                "title": "Class-3 Embarkation Differential (C vs. S)",
                "evidence": "CMH(Pclass) OR=1.906 (p=0.0006) and CMH(Pclass×Sex) OR=1.870 (p=0.0058); 1st Class NS (q=0.112) vs. 3rd Class (OR=2.603, q=0.0014).",
                "interpretation": "Port advantages stem primarily from 1st-class boarding mix, though a smaller residual Cherbourg shift in 3rd Class warrants modeling.",
            },
            {
                "title": "Class-3 Per-Person Fare Q4 Inversion",
                "evidence": "Class-3 Q4 (£8.05) survived at 15.0% vs. Q1 (£5.30) at 28.5%, explained by 67.5% solo adult men in Q4 vs. 83.7% shared tickets in Q1.",
                "interpretation": "Ticket pricing encodes group-booking composition rather than cabin quality inside 3rd Class.",
            },
            {
                "title": "Within-Class Cabin Documentation Selection",
                "evidence": "Cabin missingness 6-stratum CMH OR=0.398 (p=0.0039; C1 p=0.0299, C2 p=0.0071), while AgeMissing CMH OR=0.931 (p=0.753) stays compatible with conditional MAR under low cell power.",
                "interpretation": "Post-disaster survivor documentation likely inflated Cabin completeness; HasCabin acts as a strong observational correlate, not proof of berth rescue.",
            },
        ],
        "refuted_or_unresolved": [
            {
                "title": "Linear Age Hypothesis & Marginal Girl Disadvantage",
                "evidence": "Global Mann-Whitney p=0.1605; apparent female child <=12 drop (59.4%) caused by 23/32 traveling in 3rd Class.",
                "interpretation": "Both aggregate linear Age neutrality and aggregate lower young-girl survival collapse once stratified by Sex and Pclass.",
            },
            {
                "title": "Numeric Ticket Formatting & Tiny-N Claims",
                "evidence": "TicketIsNumeric MI=0.000 (CV5 AUC=0.474); Class-2 Large Family 100% rests on n=2; Class-3 Cabin n=12 (p=0.0795).",
                "interpretation": "Sparse edge slices and raw digit formatting carry zero reliable signal.",
            },
            {
                "title": "Unobservable Causes, Excluded Test Split & Non-Census Scope",
                "evidence": "418 competition test labels are absent; exact cabin deck locations for 77.1% of train rows and real-time individual crew decisions are unrecorded.",
                "interpretation": "Observational statistical evidence maps structured risk across competition samples—it cannot reconstruct individual causal biographies.",
            },
        ],
    }

    return evidence_room, final_verdict


def build_web_archive_payload(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Compile verified Titanic statistical profiles and compact manifest records."""
    df = prepare_analysis_frame(train, test)
    df["EmbarkedClean"] = df["Embarked"].fillna("Missing")
    df["CabinStatus"] = np.where(df["Cabin"].notna(), "Recorded", "Missing")
    df["FamilyShort"] = df["FamilyGroup"].replace(
        {"Alone (1)": "Alone", "Small (2-4)": "Small (2-4)", "Large (5+)": "Large (5+)"}
    )

    miss_res = audit_missingness(train, test)
    cat_res = categorical_survival_inference(df)
    or_df = pairwise_effect_sizes(df)
    num_res = numeric_bivariate_and_correlations(df, n_boot=500)
    conf_res = simpsons_paradox_and_interactions(df)
    nl_res = investigate_nonlinear_and_fare_paradox(df)
    pca_res = run_pca_and_clustering(df)
    net_res = analyze_ticket_network(train, test)
    ml_res = evaluate_feature_candidates_and_ml(df)

    n_train = len(df)
    n_test = len(test)
    surv_total = int(df["Survived"].sum())
    died_total = n_train - surv_total
    base_rate = float(surv_total / n_train)
    base_lo, base_hi = _wilson_ci(surv_total, n_train)

    # Observed Age histogram (explicitly accounting for 177 missing Age observations)
    obs_age = df[df["Age"].notna()].copy()
    miss_age = df[df["Age"].isna()]
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 85]
    bin_labels = ["0–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60–69", "70–80"]
    obs_age["AgeDecade"] = pd.cut(obs_age["Age"], bins=bins, right=False, labels=bin_labels)

    age_bins: list[dict[str, Any]] = []
    for lbl in bin_labels:
        sub = obs_age[obs_age["AgeDecade"] == lbl]
        n_b = len(sub)
        s_b = int(sub["Survived"].sum())
        lo_b, hi_b = _wilson_ci(s_b, n_b)
        age_bins.append(
            {
                "bin": lbl,
                "n": n_b,
                "survived": s_b,
                "perished": n_b - s_b,
                "survival_rate": round(float(s_b / n_b), 6) if n_b else 0.0,
                "wilson_low": round(lo_b, 6) if n_b else 0.0,
                "wilson_high": round(hi_b, 6) if n_b else 0.0,
                "is_missing_bin": False,
            }
        )
    m_n = len(miss_age)
    m_s = int(miss_age["Survived"].sum())
    m_lo, m_hi = _wilson_ci(m_s, m_n)
    age_bins.append(
        {
            "bin": "Missing Age",
            "n": m_n,
            "survived": m_s,
            "perished": m_n - m_s,
            "survival_rate": round(float(m_s / m_n), 6) if m_n else 0.0,
            "wilson_low": round(m_lo, 6) if m_n else 0.0,
            "wilson_high": round(m_hi, 6) if m_n else 0.0,
            "is_missing_bin": True,
        }
    )

    pclass_summary = _summarize_group(df, "Pclass", [1, 2, 3])
    pclass_labels = {"1": "1st Class", "2": "2nd Class", "3": "3rd Class"}
    for item in pclass_summary:
        item["label"] = pclass_labels[item["key"]]

    sex_summary = _summarize_group(df, "Sex", ["female", "male"])
    for item in sex_summary:
        item["label"] = "Female" if item["key"] == "female" else "Male"

    embarked_summary = _summarize_group(df, "EmbarkedClean", ["S", "C", "Q", "Missing"])
    emb_labels = {
        "S": "Southampton (S)",
        "C": "Cherbourg (C)",
        "Q": "Queenstown (Q)",
        "Missing": "Missing Port",
    }
    for item in embarked_summary:
        item["label"] = emb_labels[item["key"]]

    family_summary = _summarize_group(df, "FamilyShort", ["Alone", "Small (2-4)", "Large (5+)"])

    omni = cat_res["omnibus"].set_index("variable")
    num_biv = num_res["numeric_bivariate"].set_index("variable")
    strat_miss = miss_res["stratified_tests"]
    cmh = conf_res["cmh_C_vs_S"]

    def _or_row(substr: str) -> dict[str, Any]:
        r = or_df.loc[or_df["contrast"].str.contains(substr, regex=False)].iloc[0]
        return {
            "contrast": str(r["contrast"]),
            "n_exposed": int(r["n_exposed"]),
            "n_reference": int(r["n_reference"]),
            "rate_exposed": float(r["rate_exposed"]),
            "rate_reference": float(r["rate_reference"]),
            "risk_diff_pp": round(float(r["risk_diff"] * 100), 2),
            "rd_95_ci_pp": [round(float(r["rd_95_low"] * 100), 2), round(float(r["rd_95_high"] * 100), 2)],
            "odds_ratio": float(r["odds_ratio"]),
            "or_95_ci": [float(r["or_95_low"]), float(r["or_95_high"])],
            "fisher_p": float(r["fisher_p"]),
            "bh_fdr_q": float(r["bh_fdr_q"]),
        }

    # Precomputed authoritative preset comparisons with carefully qualified non-causal wording
    presets: list[dict[str, Any]] = [
        {
            "id": "sex-overall",
            "title": "Recorded Sex (Overall Sample)",
            "subtitle": "How large was the gap between female and male survival outcomes across all classes?",
            "groupA": {"label": "Female Passengers", "filters": {"sex": "female"}},
            "groupB": {"label": "Male Passengers", "filters": {"sex": "male"}},
            "narrative": (
                "Across all 891 labeled training observations, female survival reached 74.2% compared with "
                "18.9% among male passengers — a 55.3 percentage-point difference. While historical accounts "
                "frequently point to 'women and children first' evacuation norms alongside class-linked access, "
                "the comparison alone measures an observed statistical association, not a directly demonstrated causal mechanism."
            ),
            "caveat": (
                "Association varies sharply by class: female survival drops to 50.0% in 3rd Class (n=144) "
                "versus 96.8% in 1st Class (n=94)."
            ),
        },
        {
            "id": "class-divide",
            "title": "Socioeconomic Divide (1st vs. 3rd Class)",
            "subtitle": "Did ticket class track survival independently of headline averages?",
            "groupA": {"label": "1st Class", "filters": {"pclass": "1"}},
            "groupB": {"label": "3rd Class", "filters": {"pclass": "3"}},
            "narrative": (
                "First-class passengers in the training sample survived at 63.0% (136/216) versus "
                "24.2% (119/491) in 3rd Class. Class co-varies with higher female share, recorded cabin status, "
                "and deck proximity—making class a composite marker rather than a single isolated mechanism."
            ),
            "caveat": (
                "Observational record only: passenger class captures stacked physical, structural, and demographic "
                "correlates rather than a controlled intervention."
            ),
        },
        {
            "id": "c2-boys-vs-men",
            "title": "Hidden Age Effect (2nd-Class Boys <=12 vs. Men >12)",
            "subtitle": "Overall Age shows p=0.1605 — why does pooling conceal child survival priority?",
            "groupA": {"label": "2nd-Class Boys (<=12)", "filters": {"pclass": "2", "sex": "male", "ageBand": "Child (<=12)"}},
            "groupB": {"label": "2nd-Class Males (>12)", "filters": {"pclass": "2", "sex": "male", "ageBand": "Older (>12)"}},
            "narrative": (
                "Marginal Mann-Whitney testing on Age (n=714 observed, p=0.1605) looks neutral because "
                "life-stage patterns run in opposite directions across groups. Inside 2nd Class, every observed boy <=12 "
                "survived (9/9, 100.0%), whereas older observed males survived at 6.7% (6/90)."
            ),
            "caveat": (
                "Small-subgroup caution: Group A contains only n=9 observations (95% Wilson CI spans 70.1%–100.0%), "
                "and 11 2nd-class rows lack recorded Age."
            ),
        },
        {
            "id": "embarked-c3",
            "title": "Confounding Check (Cherbourg vs. Southampton Inside 3rd Class)",
            "subtitle": "Raw Cherbourg survival looks higher largely due to 1st-class share — what remains inside 3rd Class?",
            "groupA": {"label": "3rd Class · Cherbourg (C)", "filters": {"pclass": "3", "embarked": "C"}},
            "groupB": {"label": "3rd Class · Southampton (S)", "filters": {"pclass": "3", "embarked": "S"}},
            "narrative": (
                "Raw port comparisons exaggerate embarkation differences because 50.6% of Cherbourg passengers held "
                "1st-class tickets versus 19.7% at Southampton. Stratifying cleanly inside 3rd Class preserves an "
                "observed difference (37.9% vs. 19.0%), while inside 1st Class the port difference is not statistically robust."
            ),
            "caveat": (
                "Cochran-Mantel-Haenszel pooled OR across classes is 1.91 (p=0.0006), still subject to demographic "
                "and family-group composition differences."
            ),
        },
        {
            "id": "cabin-selection-c1",
            "title": "Missingness Warning (1st-Class Cabin Recorded vs. Missing)",
            "subtitle": "Is missing Cabin data random noise, or tied to outcome reporting inside 1st Class?",
            "groupA": {"label": "1st Class · Recorded Cabin", "filters": {"pclass": "1", "cabinStatus": "Recorded"}},
            "groupB": {"label": "1st Class · Missing Cabin", "filters": {"pclass": "1", "cabinStatus": "Missing"}},
            "narrative": (
                "Even inside 1st Class alone, passengers with recorded Cabin numbers survived at 66.5% (117/176) "
                "versus 47.5% (19/40) when Cabin is missing (Fisher p=0.0299). Recording may reflect post-event "
                "documentation or sub-tier berth allocation rather than causal protection from a manifest label."
            ),
            "caveat": (
                "Contrast with Age: Age missingness shows no significant survival association inside any individual "
                "class (Fisher p >= 0.065), supporting MAR conditional on Pclass."
            ),
        },
    ]

    for p_item in presets:
        a_f = p_item["groupA"]["filters"]
        b_f = p_item["groupB"]["filters"]
        mask_a = pd.Series(True, index=df.index)
        mask_b = pd.Series(True, index=df.index)
        for col_map, f_dict, target_mask in [("pclass", a_f, mask_a), ("pclass", b_f, mask_b)]:
            if col_map in f_dict:
                target_mask &= df["Pclass"] == int(f_dict[col_map])
        for f_dict, target_mask in [(a_f, mask_a), (b_f, mask_b)]:
            if "sex" in f_dict:
                target_mask &= df["Sex"] == f_dict["sex"]
            if "embarked" in f_dict:
                target_mask &= df["EmbarkedClean"] == f_dict["embarked"]
            if "cabinStatus" in f_dict:
                target_mask &= df["CabinStatus"] == f_dict["cabinStatus"]
            if "ageBand" in f_dict:
                if f_dict["ageBand"] == "Child (<=12)":
                    target_mask &= df["Age"].notna() & (df["Age"] <= 12.0)
                elif f_dict["ageBand"] == "Older (>12)":
                    target_mask &= df["Age"].notna() & (df["Age"] > 12.0)
        sub_a = df.loc[mask_a, "Survived"]
        sub_b = df.loc[mask_b, "Survived"]
        stats_ab = _odds_ratio_and_risk(int(sub_a.sum()), len(sub_a), int(sub_b.sum()), len(sub_b))
        p_item["python_verified"] = {
            "n_a": len(sub_a),
            "surv_a": int(sub_a.sum()),
            "n_b": len(sub_b),
            "surv_b": int(sub_b.sum()),
            **stats_ab,
        }

    # Compact typed train manifest array (891 labeled training observations)
    records = []
    for row in df.itertuples(index=False):
        age_val = None if pd.isna(row.Age) else round(float(row.Age), 2)
        age_band = (
            "Missing Age"
            if age_val is None
            else (
                "Child (<=12)"
                if age_val <= 12
                else (
                    "Teen (13-18)"
                    if age_val <= 18
                    else ("Young Adult (19-35)" if age_val <= 35 else ("Adult (36-55)" if age_val <= 55 else "Senior (56+)"))
                )
            )
        )
        records.append(
            {
                "id": int(row.PassengerId),
                "name": str(row.Name),
                "survived": int(row.Survived),
                "pclass": int(row.Pclass),
                "sex": str(row.Sex),
                "age": age_val,
                "ageBand": age_band,
                "title": str(row.TitleGroup),
                "embarked": str(row.EmbarkedClean),
                "family": str(row.FamilyShort),
                "familySize": int(row.FamilySize),
                "ticket": str(row.Ticket),
                "ticketGroupSize": int(row.TicketGroupSize),
                "cabin": str(row.CabinStatus),
                "fare": round(float(row.Fare), 2),
                "farePerPerson": round(float(row.FarePerPerson), 2),
            }
        )

    # Read-only unlabeled test split records for Archive structural transparency (survived STRICTLY null!)
    all_tickets = pd.concat([train["Ticket"], test["Ticket"]], ignore_index=True).value_counts()
    test_records = []
    test_titles = test["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip().map(TITLE_GROUP_MAP).fillna("Officer/Noble")
    for row, t_title in zip(test.itertuples(index=False), test_titles):
        age_val = None if pd.isna(row.Age) else round(float(row.Age), 2)
        t_sz = int(all_tickets.get(row.Ticket, 1))
        fare_val = 0.0 if pd.isna(row.Fare) else float(row.Fare)
        f_sz = int(row.SibSp + row.Parch + 1)
        fam_lbl = "Alone" if f_sz == 1 else ("Small (2-4)" if f_sz <= 4 else "Large (5+)")
        test_records.append(
            {
                "id": int(row.PassengerId),
                "name": str(row.Name),
                "survived": None,
                "pclass": int(row.Pclass),
                "sex": str(row.Sex),
                "age": age_val,
                "ageBand": "Missing Age" if age_val is None else "Observed",
                "title": str(t_title),
                "embarked": str(row.Embarked) if pd.notna(row.Embarked) else "Missing",
                "family": fam_lbl,
                "familySize": f_sz,
                "ticket": str(row.Ticket),
                "ticketGroupSize": t_sz,
                "cabin": "Recorded" if pd.notna(row.Cabin) else "Missing",
                "fare": None if pd.isna(row.Fare) else round(fare_val, 2),
                "farePerPerson": None if pd.isna(row.Fare) else round(fare_val / max(t_sz, 1), 2),
            }
        )

    evidence_registry = {
        "overall_outcome": {
            "id": "overall_outcome",
            "title": "Training Sample Outcome Baseline",
            "formula": "p = k / n; Wilson score 95% CI (z = 1.95996)",
            "denominator": "All labeled observations in Kaggle train.csv (n = 891)",
            "sample_size": n_train,
            "metric_summary": f"342 survived / 549 perished = {base_rate * 100:.2f}% (95% Wilson CI: {base_lo * 100:.2f}%–{base_hi * 100:.2f}%)",
            "assumptions": "Independent binomial variance estimate; 418 test.csv observations lack labels and are excluded from outcome rates.",
            "limitations": "The 891 training and 418 test records form the combined Kaggle competition dataset partitions (1,309 rows)—not an exhaustive census of everyone aboard RMS Titanic (~2,224 estimated historical passengers and crew).",
        },
        "population_missingness": {
            "id": "population_missingness",
            "title": "Age & Cabin Missingness Diagnostics",
            "formula": "Within-Pclass Fisher exact tests + 6-stratum Pclass×Sex CMH OR",
            "denominator": "Train observations per Pclass (n=216 Class 1, n=184 Class 2, n=491 Class 3)",
            "sample_size": n_train,
            "metric_summary": (
                f"Age missing: 177/891 (19.87%), with {int(miss_res['age_miss_pclass3_count'])}/177 ({miss_res['age_miss_pclass3_share'] * 100:.1f}%) in 3rd Class; "
                f"within-class Fisher p = {', '.join(f'P{int(r.Pclass)}:{r.fisher_p:.3f}' for r in strat_miss[strat_miss['variable'] == 'Age'].itertuples())}."
            ),
            "assumptions": "Conditioning on Pclass and Sex checks whether residual outcome differences remain—non-rejection is compatible with conditional MAR under low cell power, not mathematical proof of randomness.",
            "limitations": "Cabin missingness (687/891) retains survival linkage across Class 1 (p=0.0299), Class 2 (p=0.0071), and 6-stratum Pclass×Sex CMH (p=0.0039), warning of survivor-documentation selection (MNAR).",
        },
        "sex_and_class": {
            "id": "sex_and_class",
            "title": "Sex & Socioeconomic Class Associations",
            "formula": "Chi-square / Fisher exact test, Bias-corrected Bergsma Cramér's V, Haldane-Anscombe Odds Ratio, Benjamini-Hochberg FDR (q)",
            "denominator": "Complete observations per variable in train.csv (n = 891; Embarked n = 889)",
            "sample_size": n_train,
            "metric_summary": (
                f"Sex Cramér's V = {omni.loc['Sex', 'cramers_v_corrected']:.3f} (BH-FDR q = {omni.loc['Sex', 'bh_fdr_q']:.2e}); "
                f"Pclass V = {omni.loc['Pclass', 'cramers_v_corrected']:.3f} (q = {omni.loc['Pclass', 'bh_fdr_q']:.2e}); "
                f"Embarked CMH C vs S pooled OR = {cmh['cmh_pooled_or_C_vs_S']} (p = {cmh['cmh_null_p']:.4f})."
            ),
            "assumptions": "All 2x2 and R x C tests satisfy expected cell count checks or fall back to two-sided Fisher exact tests.",
            "limitations": "Statistical associations measure historical outcomes conditioned on observed covariates, not isolated causal effects.",
        },
        "age_nonlinearity": {
            "id": "age_nonlinearity",
            "title": "Global Age Test vs. Conditional Child Interaction",
            "formula": "Mann-Whitney U & Rank-Biserial r on observed Age; stratified Fisher exact test for Age <= 12 vs > 12",
            "denominator": "Observed Age records in train.csv (n = 714; 177 missing excluded from Age tests)",
            "sample_size": int(obs_age.shape[0]),
            "metric_summary": (
                f"Global observed Age Mann-Whitney p = {num_biv.loc['Age', 'mannwhitney_p']:.4f} "
                f"(rank-biserial r = {num_biv.loc['Age', 'rank_biserial_r']:.4f}); "
                "yet within 2nd-class males, Child <=12 OR vs >12 reflects 100.0% (9/9) vs 6.7% (6/90)."
            ),
            "assumptions": "Excludes 177 missing-Age rows when testing observed ages so imputed values never fabricate age effects.",
            "limitations": "Small subgroup sizes in older/child strata produce wide Wilson CIs; young girls <=12 (59.4% survival, n=32) appear lower overall due to 23/32 traveling in 3rd Class.",
        },
    }

    evidence_room, final_verdict = _build_evidence_room_and_verdict(pca_res, ml_res, net_res)

    return {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset_scope": {
            "source_name": "Kaggle Titanic Competition Dataset",
            "train_labeled_n": n_train,
            "test_unlabeled_n": n_test,
            "test_labels_available": False,
            "survived_n": surv_total,
            "perished_n": died_total,
            "overall_survival_rate": round(base_rate, 6),
            "overall_wilson_95_ci": [round(base_lo, 6), round(base_hi, 6)],
            "historical_scope_note": (
                "The 891 labeled training rows and 418 unlabeled test rows comprise the combined Kaggle competition "
                "dataset partitions (1,309 rows)—not a verified historical count of everyone aboard RMS Titanic "
                "(historically estimated at ~2,224 passengers and crew)."
            ),
        },
        "chapter01_population": {
            "pclass": pclass_summary,
            "sex": sex_summary,
            "embarked": embarked_summary,
            "family_group": family_summary,
            "age_bins": age_bins,
            "age_stats": {
                "observed_n": int(obs_age.shape[0]),
                "missing_n": m_n,
                "missing_pct": round(float(m_n / n_train * 100), 2),
                "missing_in_class3_n": int(miss_res["age_miss_pclass3_count"]),
                "median": round(float(obs_age["Age"].median()), 2),
                "iqr": [round(float(obs_age["Age"].quantile(0.25)), 2), round(float(obs_age["Age"].quantile(0.75)), 2)],
                "mean": round(float(obs_age["Age"].mean()), 2),
                "min": round(float(obs_age["Age"].min()), 2),
                "max": round(float(obs_age["Age"].max()), 2),
            },
            "fare_stats": {
                "observed_n": n_train,
                "zero_fare_n": int((df["Fare"] == 0).sum()),
                "median_ticket_fare": round(float(df["Fare"].median()), 2),
                "median_fare_per_person": round(float(df["FarePerPerson"].median()), 2),
                "max_ticket_fare": round(float(df["Fare"].max()), 2),
            },
            "test_split_metadata": {
                "n": n_test,
                "age_missing_n": int(test["Age"].isna().sum()),
                "cabin_missing_n": int(test["Cabin"].isna().sum()),
                "fare_missing_n": int(test["Fare"].isna().sum()),
                "embarked_missing_n": int(test["Embarked"].isna().sum()),
            },
        },
        "verified_contrasts": {
            "sex_all": _or_row("Sex: Female vs Male (All)"),
            "class_1_vs_3": _or_row("Class: 1 vs 3 (All)"),
            "cabin_class1": _or_row("Cabin: Recorded vs Missing (Class 1)"),
            "embarked_class3": _or_row("Embarked: C vs S (Class 3 Only)"),
        },
        "presets": presets,
        "evidence_registry": evidence_registry,
        "human_divide": _build_human_divide(df, or_df),
        "age_paradox": _build_age_paradox(df, conf_res, num_biv, nl_res),
        "family_and_networks": _build_family_and_networks(df, net_res, conf_res),
        "fare_paradox": _build_fare_paradox(df, conf_res, nl_res),
        "hidden_structure": _build_hidden_structure(df, cat_res, conf_res, num_res),
        "missing_evidence": _build_missing_evidence(train, test, miss_res),
        "evidence_room": evidence_room,
        "final_verdict": final_verdict,
        "records": records,
        "test_records": test_records,
    }


def export_web_archive_json(
    train: pd.DataFrame,
    test: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Compile deterministic full JSON contract plus split core & manifest payloads for SSR performance."""
    payload = build_web_archive_payload(train, test)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Emit split payloads when writing the primary production web archive
    if out_path.name == "atlantic_archive_v1.json":
        compact_filter_records = [
            {
                "id": r["id"],
                "survived": r["survived"],
                "pclass": r["pclass"],
                "sex": r["sex"],
                "age": r["age"],
                "ageBand": r["ageBand"],
                "embarked": r["embarked"],
                "family": r["family"],
                "cabin": r["cabin"],
            }
            for r in payload["records"]
        ]
        core_payload = {k: v for k, v in payload.items() if k not in ("records", "test_records")}
        core_payload["records"] = compact_filter_records
        core_path = out_path.parent / "atlantic_archive_core_v2.json"
        core_path.write_text(json.dumps(core_payload, separators=(",", ":")), encoding="utf-8")

        public_manifest_path = out_path.parent.parent.parent / "public" / "data" / "passenger_manifest_v2.json"
        public_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        public_manifest_path.write_text(
            json.dumps(
                {"records": payload["records"], "test_records": payload["test_records"]},
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    return out_path
