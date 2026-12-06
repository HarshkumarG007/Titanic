"""
Stage 4 — Advanced Discovery: Nonlinear Patterns, PCA/Clustering, Networks & ML-Assisted Insights.

Implements Phase 6C-E (LOWESS smoothing, Mutual Information, PCA, K-Means/GMM with
silhouette & bootstrap ARI stability), Phase 8 (feature engineering discovery & redundancy),
Phase 9 (CV permutation importance, SHAP values, PDP/ICE curves), and Phase 12
resolution of the Stage 3 Class-3 Fare quartile paradox and ticket-network homophily.
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.eda.data_quality import (
    COLOR_ACCENT,
    COLOR_DARK,
    COLOR_PERISHED,
    COLOR_PRIMARY,
    COLOR_SURVIVED,
    _df_to_markdown,
)
from src.eda.relationship_analysis import prepare_analysis_frame

logging.getLogger("matplotlib.category").setLevel(logging.WARNING)
RANDOM_STATE = 42


def investigate_nonlinear_and_fare_paradox(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Mutual Information vs linear correlations and explain Class-3 Q4 fare inversion."""
    work = df.copy()
    work["Sex_num"] = (work["Sex"] == "female").astype(int)
    work["HasCabin_num"] = (work["Cabin"].notna()).astype(int)
    work["Age_imputed"] = work["Age"].fillna(work.groupby(["Pclass", "Sex"])["Age"].transform("median"))
    work["AgeMissing"] = work["Age"].isna().astype(int)
    work["IsAlone"] = (work["FamilySize"] == 1).astype(int)
    work["TitleCode"] = work["TitleGroup"].astype("category").cat.codes
    work["EmbarkedCode"] = work["Embarked"].fillna("S").astype("category").cat.codes
    work["TicketIsNumeric"] = work["Ticket"].astype(str).str.isdigit().astype(int)

    mi_features = [
        ("Sex_num", True),
        ("TitleCode", True),
        ("Pclass", True),
        ("HasCabin_num", True),
        ("LogFarePerPerson", False),
        ("Fare", False),
        ("FamilySize", True),
        ("TicketGroupSize", True),
        ("IsAlone", True),
        ("Age_imputed", False),
        ("SibSp", True),
        ("Parch", True),
        ("EmbarkedCode", True),
        ("AgeMissing", True),
        ("TicketIsNumeric", True),
    ]
    X_mi = work[[c for c, _ in mi_features]]
    disc_mask = [d for _, d in mi_features]
    mi_scores = mutual_info_classif(
        X_mi, work["Survived"].values, discrete_features=disc_mask, random_state=RANDOM_STATE
    )

    mi_rows = []
    for (col, _), mi in zip(mi_features, mi_scores):
        sp_r = float(stats.spearmanr(work[col], work["Survived"]).statistic)
        mi_rows.append(
            {
                "feature": col,
                "mutual_info": round(float(mi), 4),
                "abs_spearman_r": round(abs(sp_r), 4),
                "spearman_r": round(sp_r, 4),
                "nonlinearity_ratio": round(float(mi) / max(abs(sp_r), 0.05), 3),
            }
        )
    mi_df = pd.DataFrame(mi_rows).sort_values("mutual_info", ascending=False).reset_index(drop=True)

    # Resolve Class-3 FarePerPerson Q4 survival inversion observed in Stage 3
    p3 = work[work["Pclass"] == 3].copy()
    p3["FareQuartile"] = pd.qcut(
        p3["FarePerPerson"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"], duplicates="drop"
    )
    p3["IsSoloMale"] = ((p3["Sex"] == "male") & (p3["FamilySize"] == 1)).astype(int)
    p3["IsSharedTicket_num"] = (p3["TicketGroupSize"] > 1).astype(int)
    p3_fare_breakdown = (
        p3.groupby("FareQuartile", observed=False)
        .agg(
            n=("Survived", "count"),
            median_fare_pp=("FarePerPerson", "median"),
            survival_rate=("Survived", "mean"),
            male_pct=("Sex", lambda s: float((s == "male").mean())),
            solo_male_pct=("IsSoloMale", "mean"),
            shared_ticket_pct=("IsSharedTicket_num", "mean"),
        )
        .reset_index()
    )

    return {
        "mutual_info": mi_df,
        "class3_fare_paradox": p3_fare_breakdown,
    }


def run_pca_and_clustering(df: pd.DataFrame) -> dict[str, Any]:
    """Perform PCA and K-Means / GMM clustering (without Survived) with stability verification."""
    work = df.copy()
    work["Sex_female"] = (work["Sex"] == "female").astype(float)
    work["HasCabin_num"] = (work["Cabin"].notna()).astype(float)
    work["Age_fill"] = work["Age"].fillna(work.groupby(["Pclass", "Sex"])["Age"].transform("median"))

    cluster_cols = [
        "Pclass",
        "Sex_female",
        "Age_fill",
        "LogFarePerPerson",
        "FamilySize",
        "TicketGroupSize",
        "HasCabin_num",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(work[cluster_cols].values)

    pca = PCA(n_components=4, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=cluster_cols,
        columns=[f"PC{i}" for i in range(1, 5)],
    ).round(3)

    # Evaluate k = 2..7 with Silhouette & Bootstrap Subsample ARI stability
    rng = np.random.default_rng(RANDOM_STATE)
    stab_rows = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels_km = km.fit_predict(X_scaled)
        sil_km = float(silhouette_score(X_scaled, labels_km))

        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=RANDOM_STATE)
        labels_gmm = gmm.fit_predict(X_scaled)
        sil_gmm = float(silhouette_score(X_scaled, labels_gmm))

        # 20 bootstrap 80%-subsample ARI stability checks against full-fit KMeans
        aris = []
        n_sub = int(0.8 * len(X_scaled))
        for seed in range(20):
            idx = rng.choice(len(X_scaled), size=n_sub, replace=False)
            km_sub = KMeans(n_clusters=k, n_init=10, random_state=seed)
            sub_lbl = km_sub.fit_predict(X_scaled[idx])
            aris.append(float(adjusted_rand_score(labels_km[idx], sub_lbl)))

        stab_rows.append(
            {
                "k": k,
                "kmeans_silhouette": round(sil_km, 4),
                "kmeans_bootstrap_ari": round(float(np.mean(aris)), 4),
                "gmm_silhouette": round(sil_gmm, 4),
            }
        )

    stab_df = pd.DataFrame(stab_rows)
    # Pick k with highest combined Silhouette & stability (for k >= 3 to avoid trivial binary gender split)
    cand_k = stab_df[stab_df["k"] >= 3].sort_values(
        by=["kmeans_bootstrap_ari", "kmeans_silhouette"], ascending=False
    )
    best_k = int(cand_k.iloc[0]["k"])
    km_best = KMeans(n_clusters=best_k, n_init=25, random_state=RANDOM_STATE)
    work["Cluster"] = km_best.fit_predict(X_scaled)
    work["PC1"] = X_pca[:, 0]
    work["PC2"] = X_pca[:, 1]

    cluster_profiles = (
        work.groupby("Cluster")
        .agg(
            n=("Survived", "count"),
            survival_rate=("Survived", "mean"),
            pct_female=("Sex_female", "mean"),
            mean_pclass=("Pclass", "mean"),
            mean_age=("Age_fill", "mean"),
            median_fare_pp=("FarePerPerson", "median"),
            mean_family_size=("FamilySize", "mean"),
            pct_has_cabin=("HasCabin_num", "mean"),
        )
        .reset_index()
        .sort_values("survival_rate", ascending=False)
    )

    return {
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "loadings": loadings_df,
        "stability": stab_df,
        "best_k": best_k,
        "cluster_profiles": cluster_profiles,
        "pca_coords": work[["PC1", "PC2", "Cluster", "Survived", "Pclass", "Sex"]],
    }


def analyze_ticket_network(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Build a NetworkX graph of shared tickets and measure train-set survival homophily."""
    g = nx.Graph()
    for _, row in train.iterrows():
        g.add_node(
            int(row["PassengerId"]),
            ticket=str(row["Ticket"]),
            survived=int(row["Survived"]),
            pclass=int(row["Pclass"]),
            sex=str(row["Sex"]),
        )

    for _, grp in train.groupby("Ticket"):
        pids = [int(p) for p in grp["PassengerId"].tolist()]
        if len(pids) > 1:
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    g.add_edge(pids[i], pids[j])

    components = list(nx.connected_components(g))
    multi_comps = [c for c in components if len(c) >= 2]

    # Measure within-component survival homogeneity (all survived or all died)
    homog_rows = []
    for comp in multi_comps:
        nodes = sorted(comp)
        survs = [g.nodes[n]["survived"] for n in nodes]
        sexes = [g.nodes[n]["sex"] for n in nodes]
        pclass = g.nodes[nodes[0]]["pclass"]
        homog_rows.append(
            {
                "size_in_train": len(nodes),
                "pclass": pclass,
                "has_male_and_female": len(set(sexes)) > 1,
                "mean_survival": float(np.mean(survs)),
                "unanimous_outcome": len(set(survs)) == 1,
            }
        )
    comp_df = pd.DataFrame(homog_rows)

    # Compare actual unanimous rate vs random label permutation baseline across identical component sizes
    rng = np.random.default_rng(RANDOM_STATE)
    y_all = train["Survived"].values.copy()
    pid_to_idx = {int(pid): idx for idx, pid in enumerate(train["PassengerId"].values)}
    comp_idx_lists = [[pid_to_idx[p] for p in c] for c in multi_comps]
    actual_unanimous = float(comp_df["unanimous_outcome"].mean())
    perm_unanimous = []
    for _ in range(500):
        y_perm = rng.permutation(y_all)
        u = [len(set(y_perm[idxs])) == 1 for idxs in comp_idx_lists]
        perm_unanimous.append(float(np.mean(u)))
    perm_p = float(np.mean(np.array(perm_unanimous) >= actual_unanimous))

    # Also measure assortativity on the non-trivial subgraph
    sub_g = g.subgraph([n for c in multi_comps for n in c])
    assortativity = float(nx.attribute_assortativity_coefficient(sub_g, "survived"))

    return {
        "n_nodes": g.number_of_nodes(),
        "n_edges": g.number_of_edges(),
        "n_multi_components_train": len(multi_comps),
        "passengers_in_multi_components": sum(len(c) for c in multi_comps),
        "actual_unanimous_rate": round(actual_unanimous, 4),
        "random_perm_unanimous_mean": round(float(np.mean(perm_unanimous)), 4),
        "permutation_p": perm_p,
        "survival_assortativity": round(assortativity, 4),
        "component_summary": (
            comp_df.groupby("size_in_train")
            .agg(
                n_groups=("mean_survival", "count"),
                mean_survival=("mean_survival", "mean"),
                unanimous_rate=("unanimous_outcome", "mean"),
            )
            .reset_index()
        ),
        "graph": sub_g,
    }


def evaluate_feature_candidates_and_ml(df: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate engineered feature candidates + SHAP, Permutation Importance & PDP/ICE on train.csv.

    Used strictly for exploratory interpretation (5-fold CV on train.csv), never touching test labels.
    """
    work = df.copy()
    work["Sex_female"] = (work["Sex"] == "female").astype(float)
    work["HasCabin_num"] = (work["Cabin"].notna()).astype(float)
    work["Deck"] = work["Cabin"].fillna("Missing").astype(str).str[0]
    work["Age_fill"] = work["Age"].fillna(work.groupby(["Pclass", "Sex"])["Age"].transform("median"))
    work["AgeMissing"] = work["Age"].isna().astype(float)
    work["IsAlone"] = (work["FamilySize"] == 1).astype(float)
    work["IsSmallFamily"] = work["FamilySize"].between(2, 4).astype(float)
    work["IsBoy"] = (work["TitleGroup"] == "Master").astype(float)
    work["TicketIsNumeric"] = work["Ticket"].astype(str).str.isdigit().astype(float)
    work["TitleCode"] = work["TitleGroup"].astype("category").cat.codes.astype(float)
    work["EmbarkedCode"] = work["Embarked"].fillna("S").astype("category").cat.codes.astype(float)
    work["DeckCode"] = work["Deck"].astype("category").cat.codes.astype(float)

    y = work["Survived"].values
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Single-feature CV ROC-AUC screening (transparent predictive strength of individual engineered traits)
    candidate_defs = [
        ("Sex_female", "Recorded binary sex"),
        ("TitleCode", "Normalized social title extracted from Name"),
        ("Pclass", "Ticket socioeconomic class (1/2/3)"),
        ("HasCabin_num", "Binary flag indicating recorded Cabin"),
        ("DeckCode", "First character of Cabin (M if missing)"),
        ("LogFarePerPerson", "log1p(Fare / manifest TicketGroupSize)"),
        ("Fare", "Raw total ticket fare"),
        ("TicketGroupSize", "Co-travelers sharing Ticket across manifest"),
        ("FamilySize", "SibSp + Parch + 1"),
        ("IsSmallFamily", "FamilySize between 2 and 4"),
        ("IsAlone", "FamilySize == 1"),
        ("IsBoy", "Title == 'Master' (male child proxy)"),
        ("Age_fill", "Age imputed by Pclass x Sex median"),
        ("AgeMissing", "Binary flag for missing Age"),
        ("EmbarkedCode", "Embarkation port code"),
        ("TicketIsNumeric", "Whether Ticket contains digits only"),
    ]
    cand_rows = []
    for col, desc in candidate_defs:
        aucs = cross_val_score(
            RandomForestClassifier(n_estimators=80, max_depth=3, random_state=RANDOM_STATE),
            work[[col]], y, cv=cv5, scoring="roc_auc",
        )
        sp_r = float(stats.spearmanr(work[col], y).statistic)
        cand_rows.append(
            {
                "feature": col,
                "definition": desc,
                "spearman_r": round(sp_r, 4),
                "single_feat_cv5_auc": round(float(aucs.mean()), 4),
            }
        )
    cand_df = pd.DataFrame(cand_rows).sort_values("single_feat_cv5_auc", ascending=False).reset_index(drop=True)

    # Multi-feature exploratory model for OOF Permutation Importance, SHAP & PDP/ICE
    model_cols = [
        "Sex_female",
        "Pclass",
        "Age_fill",
        "LogFarePerPerson",
        "FamilySize",
        "TicketGroupSize",
        "HasCabin_num",
        "IsBoy",
        "AgeMissing",
        "EmbarkedCode",
    ]
    X_mod = work[model_cols]

    perm_fold_list = []
    shap_oof = np.zeros_like(X_mod.values, dtype=float)
    gb_clf = GradientBoostingClassifier(
        n_estimators=160, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=RANDOM_STATE
    )
    rf_clf = RandomForestClassifier(
        n_estimators=250, max_depth=6, min_samples_leaf=3, random_state=RANDOM_STATE
    )

    gb_aucs = []
    for tr_i, va_i in cv5.split(X_mod, y):
        gb_f = GradientBoostingClassifier(
            n_estimators=160, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=RANDOM_STATE
        ).fit(X_mod.iloc[tr_i], y[tr_i])
        gb_aucs.append(float(roc_auc_score(y[va_i], gb_f.predict_proba(X_mod.iloc[va_i])[:, 1])))

        perm = permutation_importance(
            gb_f, X_mod.iloc[va_i], y[va_i], n_repeats=15, scoring="roc_auc", random_state=RANDOM_STATE
        )
        perm_fold_list.append(perm.importances_mean)

        explainer = shap.TreeExplainer(gb_f)
        sv = explainer.shap_values(X_mod.iloc[va_i])
        if isinstance(sv, list):
            sv = sv[1]
        shap_oof[va_i] = sv

    perm_arr = np.vstack(perm_fold_list)
    # Fit full-train reference model for PDP/ICE visualization (interpretive only)
    gb_full = gb_clf.fit(X_mod, y)
    rf_full = rf_clf.fit(X_mod, y)

    imp_df = pd.DataFrame(
        {
            "feature": model_cols,
            "perm_auc_drop_mean": perm_arr.mean(axis=0).round(4),
            "perm_auc_drop_std": perm_arr.std(axis=0).round(4),
            "mean_abs_shap": np.abs(shap_oof).mean(axis=0).round(4),
            "rf_gini_importance": rf_full.feature_importances_.round(4),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return {
        "candidate_screening": cand_df,
        "importance_comparison": imp_df,
        "cv5_gb_mean_auc": round(float(np.mean(gb_aucs)), 4),
        "X_mod": X_mod,
        "shap_oof": shap_oof,
        "gb_full": gb_full,
    }


def generate_stage4_figures(
    df: pd.DataFrame,
    nl_res: dict[str, Any],
    pca_res: dict[str, Any],
    net_res: dict[str, Any],
    ml_res: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate the three Stage 4 advanced discovery figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 08: LOWESS Continuous Age Curves, Nonlinear MI vs Linear r & Class-3 Fare Paradox
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))

    age_df = df[df["Age"].notna()].copy()
    palette_sp = {
        ("female", 1): ("#1b4332", "-"),
        ("female", 2): ("#40916c", "--"),
        ("female", 3): ("#74c69d", ":"),
        ("male", 1): ("#023e8a", "-"),
        ("male", 2): ("#0077b6", "--"),
        ("male", 3): ("#e63946", ":"),
    }
    for (sex, pclass), (col, ls) in palette_sp.items():
        sub = age_df[(age_df["Sex"] == sex) & (age_df["Pclass"] == pclass)].sort_values("Age")
        if len(sub) >= 12:
            # it=0 disables IRLS outlier rejection so binary 0/1 outcomes do not collapse to 0 or 1
            sm = lowess(sub["Survived"].values, sub["Age"].values, frac=0.60, it=0, return_sorted=True)
            axes[0].plot(sm[:, 0], np.clip(sm[:, 1], 0, 1), color=col, ls=ls, lw=2.2, label=f"{sex[0].upper()} P{pclass} (n={len(sub)})")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Smoothed Survival Probability (LOWESS, it=0)")
    axes[0].set_title("A. Continuous Age Survival Curves (LOWESS)\n(Child Advantage in Males Drops Steeply by Teen Years)")
    axes[0].legend(fontsize=8, ncol=2, loc="center right")

    mi_df = nl_res["mutual_info"]
    axes[1].scatter(mi_df["abs_spearman_r"], mi_df["mutual_info"], color=COLOR_ACCENT, s=65, edgecolor=COLOR_DARK)
    offsets = {
        "LogFarePerPerson": (-35, -12),
        "Fare": (5, 4),
        "TicketGroupSize": (-10, 6),
        "Pclass": (5, -2),
        "HasCabin_num": (5, -8),
    }
    for _, row in mi_df.head(9).iterrows():
        dx, dy = offsets.get(row["feature"], (5, 3))
        axes[1].annotate(
            row["feature"],
            (row["abs_spearman_r"], row["mutual_info"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.8,
        )
    axes[1].set_xlabel("|Spearman Rank Correlation| with Survival")
    axes[1].set_ylabel("Mutual Information (nats)")
    axes[1].set_title("B. Linear vs Nonlinear Signal Strength\n(High MI at Low |r| Reveals Nonlinearity)")

    p3f = nl_res["class3_fare_paradox"]
    x_q = np.arange(len(p3f))
    w = 0.36
    axes[2].bar(x_q - w / 2, p3f["survival_rate"], w, color=COLOR_SURVIVED, label="Survival Rate")
    axes[2].bar(x_q + w / 2, p3f["solo_male_pct"], w, color=COLOR_PERISHED, alpha=0.85, label="Solo Male Share")
    axes[2].set_xticks(x_q)
    axes[2].set_xticklabels([f"{q}\n(£{m:.2f})" for q, m in zip(p3f["FareQuartile"], p3f["median_fare_pp"])], fontsize=8)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_ylabel("Proportion")
    axes[2].set_title("C. Class-3 FarePerPerson Q4 Inversion Explained\n(Q4 £8.05 Dominated by Solo Adult Males)")
    axes[2].legend(loc="upper left", fontsize=8.5)
    for i, r in p3f.iterrows():
        axes[2].text(i - w / 2, r["survival_rate"] + 0.02, f"{r['survival_rate']:.0%}", ha="center", fontsize=8)
        axes[2].text(i + w / 2, r["solo_male_pct"] + 0.02, f"{r['solo_male_pct']:.0%}", ha="center", fontsize=8)

    fig.suptitle(
        "Stage 4 Nonlinear Discovery: Continuous Age Curves, Mutual Information & Class-3 Fare Confounding",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    p8 = figures_dir / "08_nonlinear_lowess_and_mi.png"
    fig.savefig(p8, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p8)

    # ------------------------------------------------------------------
    # Figure 09: PCA Archetypes, Clustering Stability & Ticket Network Homophily
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))

    coords = pca_res["pca_coords"]
    evr = pca_res["explained_variance_ratio"]
    sns.scatterplot(
        data=coords, x="PC1", y="PC2", hue="Cluster", style="Survived",
        palette="Set2", alpha=0.75, s=42, ax=axes[0],
    )
    axes[0].set_xlabel(f"PC1 ({evr[0]:.1%} Var: SES / Class & Fare)")
    axes[0].set_ylabel(f"PC2 ({evr[1]:.1%} Var: Family & Ticket Group)")
    axes[0].set_title(f"A. Unsupervised Passenger Archetypes (k={pca_res['best_k']})\n(Fitted Without Target Labels)")
    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)

    cp = pca_res["cluster_profiles"].sort_values("survival_rate", ascending=True)
    bars = axes[1].barh(
        [f"Cluster {int(c)} (n={int(n)})" for c, n in zip(cp["Cluster"], cp["n"])],
        cp["survival_rate"], color=COLOR_PRIMARY,
    )
    axes[1].set_xlim(0, 1.24)
    axes[1].set_xlabel("Observed Empirical Survival Rate")
    axes[1].set_title("B. Cluster Survival Rates & Profiles\n(Archetypes Separate Without Label Supervision)")
    for b, (_, row) in zip(bars, cp.iterrows()):
        axes[1].text(
            row["survival_rate"] + 0.02, b.get_y() + b.get_height() / 2,
            f"{row['survival_rate']:.0%} (P~{row['mean_pclass']:.1f}, F={row['pct_female']:.0%})",
            va="center", fontsize=8,
        )

    # Panel C: Ticket Network Component Survival Homophily
    comp_sum = net_res["component_summary"]
    axes[2].bar(comp_sum["size_in_train"].astype(str), comp_sum["unanimous_rate"], color=COLOR_ACCENT, alpha=0.85, label="Observed Unanimous Rate")
    axes[2].axhline(
        net_res["random_perm_unanimous_mean"], color=COLOR_PERISHED, ls="--", lw=1.8,
        label=f"Random Perm Baseline ({net_res['random_perm_unanimous_mean']:.1%})",
    )
    axes[2].set_ylim(0, 1.25)
    axes[2].set_xlabel("Train Ticket Component Size")
    axes[2].set_ylabel("Share of Groups with Unanimous Outcome")
    axes[2].set_title(
        f"C. Ticket Network Outcome Homophily\n(Observed {net_res['actual_unanimous_rate']:.1%}, Assortativity={net_res['survival_assortativity']:.2f}, p={net_res['permutation_p']:.3f})"
    )
    axes[2].legend(fontsize=8, loc="upper left", ncol=1, frameon=True)
    for i, r in comp_sum.iterrows():
        axes[2].text(i, r["unanimous_rate"] + 0.02, f"n={int(r['n_groups'])}", ha="center", fontsize=8)

    fig.suptitle(
        "Stage 4 Latent Structure: PCA Segmentation, Cluster Stability & Shared-Ticket Network Homophily",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    p9 = figures_dir / "09_pca_clustering_and_network.png"
    fig.savefig(p9, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p9)

    # ------------------------------------------------------------------
    # Figure 10: OOF Permutation Importance, SHAP Summary & PDP/ICE Nonlinearity
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16.2, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.25], wspace=0.32)

    ax0 = fig.add_subplot(gs[0, 0])
    imp = ml_res["importance_comparison"].sort_values("perm_auc_drop_mean", ascending=True)
    ax0.barh(
        imp["feature"], imp["perm_auc_drop_mean"],
        xerr=imp["perm_auc_drop_std"], color=COLOR_PRIMARY, capsize=3,
    )
    ax0.set_xlabel("OOF ROC-AUC Drop When Permuted")
    ax0.set_title(f"A. 5-Fold OOF Permutation Importance\n(GB Mean CV AUC = {ml_res['cv5_gb_mean_auc']:.3f})")

    ax1 = fig.add_subplot(gs[0, 1])
    shap_vals = ml_res["shap_oof"]
    X_mod = ml_res["X_mod"]
    order = np.argsort(np.abs(shap_vals).mean(axis=0))
    feat_names = list(X_mod.columns)
    for pos, f_idx in enumerate(order):
        sv_col = shap_vals[:, f_idx]
        fv = X_mod.iloc[:, f_idx].values
        fv_norm = (fv - np.min(fv)) / max(np.ptp(fv), 1e-9)
        jitter = np.linspace(-0.22, 0.22, len(sv_col))
        ax1.scatter(sv_col, np.full_like(sv_col, pos) + jitter, c=fv_norm, cmap="coolwarm", s=8, alpha=0.55)
    ax1.axvline(0.0, color=COLOR_DARK, ls="--", lw=1.0)
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels([feat_names[i] for i in order], fontsize=8.5)
    ax1.set_xlabel("Out-of-Fold SHAP Value (Log-Odds Impact)")
    ax1.set_title("B. OOF SHAP Directional Effects\n(Blue=Low Feature Value, Red=High)")

    ax2 = fig.add_subplot(gs[0, 2])
    PartialDependenceDisplay.from_estimator(
        ml_res["gb_full"], X_mod, features=["Age_fill", "LogFarePerPerson"],
        kind="both", subsample=80, random_state=RANDOM_STATE, ax=ax2,
        ice_lines_kw={"color": "#457b9d", "alpha": 0.14, "linewidth": 0.7},
        pd_line_kw={"color": "#d95f5f", "linewidth": 2.4},
    )
    ax2.set_title("C. PDP (Red) & ICE (Blue) Curves\n(Sharp Age <12 Drop & LogFare Step)")

    fig.suptitle(
        "Stage 4 ML-Assisted Discovery: OOF Permutation, SHAP Attribution & Partial Dependence (Exploratory Only)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    p10 = figures_dir / "10_ml_shap_pdp_discovery.png"
    fig.savefig(p10, dpi=150, bbox_inches="tight")
    plt.close(fig)
    created.append(p10)

    return created


def run_stage4_discovery(project_root: Path | None = None) -> dict[str, Any]:
    """Execute Stage 4 nonlinear, unsupervised, network, and ML-assisted discovery."""
    root = project_root or Path(__file__).resolve().parents[2]
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")

    df = prepare_analysis_frame(train, test)
    nl_res = investigate_nonlinear_and_fare_paradox(df)
    pca_res = run_pca_and_clustering(df)
    net_res = analyze_ticket_network(train, test)
    ml_res = evaluate_feature_candidates_and_ml(df)

    figures_dir = root / "reports" / "figures"
    findings_dir = root / "reports" / "findings"
    findings_dir.mkdir(parents=True, exist_ok=True)

    figures = generate_stage4_figures(df, nl_res, pca_res, net_res, ml_res, figures_dir)
    report_path = findings_dir / "03_advanced_discovery_and_ml_insights.md"
    _write_stage4_report(report_path, nl_res, pca_res, net_res, ml_res, figures)

    return {
        "nl_res": nl_res,
        "pca_res": pca_res,
        "net_res": net_res,
        "ml_res": ml_res,
        "figures": figures,
        "report_path": report_path,
    }


def _write_stage4_report(
    report_path: Path,
    nl_res: dict[str, Any],
    pca_res: dict[str, Any],
    net_res: dict[str, Any],
    ml_res: dict[str, Any],
    figures: list[Path],
) -> None:
    """Write structured Stage 4 advanced discovery report."""
    evr = pca_res["explained_variance_ratio"]
    lines = [
        "# Stage 4 — Advanced Discovery, Nonlinearity, Clustering & ML-Assisted Insights",
        "",
        "## 1. Nonlinear Signal vs Linear Correlation (`Mutual Information`)",
        _df_to_markdown(nl_res["mutual_info"]),
        "",
        "## 2. Resolution of the Class-3 `FarePerPerson` Q4 Inversion",
        _df_to_markdown(nl_res["class3_fare_paradox"]),
        "",
        "> **Interpretation:** In Class 3, `Q4 (Highest)` per-person fares (`~£8.05`) are heavily concentrated among **solo adult males** traveling on single-berth tickets, whereas `Q1/Q2` include shared family/group tickets containing women and children — creating an apparent negative fare-survival gradient inside Class 3 driven by demographic composition.",
        "",
        "## 3. PCA & Unsupervised Passenger Archetypes (Target-Free)",
        f"- **PCA Variance Explained (`PC1–PC4`):** `{evr[0]:.1%}`, `{evr[1]:.1%}`, `{evr[2]:.1%}`, `{evr[3]:.1%}` (cumulative `{sum(evr):.1%}`). PCA reveals a primary SES axis (`Pclass`/`Fare`/`HasCabin`) and a secondary group-size axis (`FamilySize`/`TicketGroupSize`), though linear projections cannot isolate discrete categorical interactions like `Sex × Pclass`.",
        "",
        "### PCA Component Loadings",
        _df_to_markdown(pca_res["loadings"].reset_index().rename(columns={"index": "feature"})),
        "",
        "### Cluster Stability Sweep ($k = 2..7$)",
        _df_to_markdown(pca_res["stability"]),
        "",
        f"### Unsupervised Cluster Profiles (`k = {pca_res['best_k']}` K-Means)",
        _df_to_markdown(pca_res["cluster_profiles"]),
        "",
        "## 4. Shared-Ticket Network Analysis (`NetworkX` on `train.csv`)",
        f"- **Multi-Passenger Ticket Components in Train:** `{net_res['n_multi_components_train']}` groups covering `{net_res['passengers_in_multi_components']}` passengers (`{net_res['n_edges']}` co-ticket edges).",
        f"- **Outcome Homophily:** **`{net_res['actual_unanimous_rate']:.1%}`** of shared-ticket groups had unanimous outcomes (all survived or all perished) vs **`{net_res['random_perm_unanimous_mean']:.1%}`** under 500 random label permutations ($p = {net_res['permutation_p']:.4f}$; survival assortativity coefficient = `{net_res['survival_assortativity']}`).",
        "",
        _df_to_markdown(net_res["component_summary"]),
        "",
        "## 5. Feature Engineering Discovery & Exploratory ML Attribution",
        "### Single-Feature 5-Fold CV ROC-AUC Screening",
        _df_to_markdown(ml_res["candidate_screening"]),
        "",
        f"### Multi-Feature OOF Permutation Importance, Mean |SHAP| & Gini Comparison (`5-Fold GB AUC = {ml_res['cv5_gb_mean_auc']}`)",
        _df_to_markdown(ml_res["importance_comparison"]),
        "",
        "> **Methodological Caution:** Permutation importance measures AUC loss under feature shuffling (breaking correlations, so collinear features split credit), whereas SHAP distributes marginal log-odds contributions additively and Gini split importance favors high-cardinality continuous features (`Age_fill`, `LogFarePerPerson`). None of these importance metrics establish causal impact.",
        "",
        "## 6. Generated Figures",
    ]
    for fig_p in figures:
        lines.append(f"- [`{fig_p.name}`](../figures/{fig_p.name})")

    report_path.write_text("\n".join(lines), encoding="utf-8")
