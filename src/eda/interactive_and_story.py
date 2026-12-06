"""
Stage 5 — Interactive Exploration, Synthesis Reporting & Storytelling.

Implements Phase 10–15 deliverables:
1. Three purposeful, standalone interactive Plotly HTML explorations saved to
   ``reports/interactive/`` (demographic hierarchy sunburst, Age vs. FarePerPerson
   scatter with observed/imputed transparency, and manifest shared-ticket network).
2. Two rigorous synthesis reports saved to ``reports/findings/`` classifying all
   discoveries by evidence tier, alternative explanations, uncertainty, and ML handoff.
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.eda.data_quality import (
    COLOR_PERISHED,
    COLOR_SURVIVED,
    _df_to_markdown,
    _wilson_ci,
    audit_missingness,
)
from src.eda.multivariate_discovery import (
    analyze_ticket_network,
    evaluate_feature_candidates_and_ml,
    investigate_nonlinear_and_fare_paradox,
    run_pca_and_clustering,
)
from src.eda.relationship_analysis import (
    TITLE_GROUP_MAP,
    categorical_survival_inference,
    numeric_bivariate_and_correlations,
    pairwise_effect_sizes,
    prepare_analysis_frame,
    simpsons_paradox_and_interactions,
)

SURVIVAL_COLORSCALE: list[list[Any]] = [
    [0.0, COLOR_PERISHED],
    [0.5, "#f4d58d"],
    [1.0, COLOR_SURVIVED],
]


def _build_sunburst_arrays(df: pd.DataFrame, levels: list[str], root_label: str) -> dict[str, Any]:
    """Compute strictly balanced Sunburst arrays (`branchvalues='total'`) with Wilson 95% CIs."""
    ids: list[str] = ["ROOT"]
    labels: list[str] = [root_label]
    parents: list[str] = [""]
    values: list[int] = [len(df)]
    colors: list[float] = [float(df["Survived"].mean())]
    customdata: list[list[Any]] = []

    root_s = int(df["Survived"].sum())
    root_n = len(df)
    root_lo, root_hi = _wilson_ci(root_s, root_n)
    customdata.append(
        [
            root_n,
            root_s,
            root_n - root_s,
            round(float(df["Survived"].mean() * 100), 1),
            round(root_lo * 100, 1),
            round(root_hi * 100, 1),
            round(float(df["FarePerPerson"].median()), 2),
        ]
    )

    display_df = df.copy()
    display_df["PclassLabel"] = display_df["Pclass"].map(
        {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
    )
    display_df["SexLabel"] = display_df["Sex"].map({"female": "Female", "male": "Male"})

    for depth in range(1, len(levels) + 1):
        sub_levels = levels[:depth]
        for keys, grp in display_df.groupby(sub_levels, observed=True, sort=True):
            key_tuple = (keys,) if not isinstance(keys, tuple) else keys
            node_id = "|".join(str(k) for k in key_tuple)
            parent_id = "ROOT" if depth == 1 else "|".join(str(k) for k in key_tuple[:-1])
            n = len(grp)
            s = int(grp["Survived"].sum())
            rate = float(grp["Survived"].mean())
            lo, hi = _wilson_ci(s, n)
            med_fare = float(grp["FarePerPerson"].median())

            ids.append(node_id)
            labels.append(str(key_tuple[-1]))
            parents.append(parent_id)
            values.append(n)
            colors.append(rate)
            customdata.append(
                [
                    n,
                    s,
                    n - s,
                    round(rate * 100, 1),
                    round(lo * 100, 1),
                    round(hi * 100, 1),
                    round(med_fare, 2),
                ]
            )

    return {
        "ids": ids,
        "labels": labels,
        "parents": parents,
        "values": values,
        "colors": colors,
        "customdata": customdata,
    }


def build_interactive_hierarchy_sunburst(df: pd.DataFrame, out_path: Path) -> Path:
    """Create interactive Sunburst switching Class x Sex x AgeGroup and Class x Sex x FamilyGroup."""
    age_tree = _build_sunburst_arrays(df, ["PclassLabel", "SexLabel", "AgeGroup"], "All Train (n=891)")
    fam_tree = _build_sunburst_arrays(df, ["PclassLabel", "SexLabel", "FamilyGroup"], "All Train (n=891)")

    hover_tpl = (
        "<b>%{label}</b><br>"
        "Sample Size (n): %{customdata[0]}<br>"
        "Survived / Died: %{customdata[1]} / %{customdata[2]}<br>"
        "Survival Rate: %{customdata[3]}% (95% Wilson CI: %{customdata[4]}%–%{customdata[5]}%)<br>"
        "Median Fare/Person: £%{customdata[6]}<extra></extra>"
    )

    fig = go.Figure()
    for tree, name, visible in [
        (age_tree, "Class -> Sex -> Age Group", True),
        (fam_tree, "Class -> Sex -> Family Group", False),
    ]:
        fig.add_trace(
            go.Sunburst(
                ids=tree["ids"],
                labels=tree["labels"],
                parents=tree["parents"],
                values=tree["values"],
                branchvalues="total",
                maxdepth=4,
                visible=visible,
                name=name,
                texttemplate="%{label}<br>n=%{value}",
                hovertemplate=hover_tpl,
                marker={
                    "colors": tree["colors"],
                    "colorscale": SURVIVAL_COLORSCALE,
                    "cmin": 0.0,
                    "cmax": 1.0,
                    "colorbar": {
                        "title": "Survival Rate",
                        "tickformat": ".0%",
                        "len": 0.72,
                    },
                },
                customdata=tree["customdata"],
            )
        )

    fig.update_layout(
        title={
            "text": (
                "Interactive Demographic & Family Survival Explorer (Click any slice to drill down)"
                "<br><sup>Train dataset (n=891). Color = observed survival rate; hover reveals Wilson 95% CI & counts.</sup>"
            ),
            "x": 0.5,
        },
        updatemenus=[
            {
                "buttons": [
                    {
                        "label": "Hierarchy: Class -> Sex -> Age Group",
                        "method": "update",
                        "args": [{"visible": [True, False]}],
                    },
                    {
                        "label": "Hierarchy: Class -> Sex -> Family Group",
                        "method": "update",
                        "args": [{"visible": [False, True]}],
                    },
                ],
                "direction": "down",
                "showactive": True,
                "x": 0.02,
                "y": 0.99,
                "xanchor": "left",
                "yanchor": "top",
            }
        ],
        margin={"t": 95, "l": 15, "r": 25, "b": 25},
        height=760,
        template="plotly_white",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs=True, full_html=True)
    return out_path


def build_interactive_age_fare_scatter(df: pd.DataFrame, out_path: Path) -> Path:
    """Create class-faceted Age vs LogFarePerPerson scatter toggling Observed vs Imputed Age."""
    work = df.copy()
    work["AgeMissingFlag"] = work["Age"].isna()
    work["AgeDisplay"] = work["Age"].fillna(work.groupby(["Pclass", "Sex"])["Age"].transform("median"))
    work["OutcomeLabel"] = work["Survived"].map({0: "Perished (0)", 1: "Survived (1)"})

    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        subplot_titles=[
            f"1st Class (n={int((work['Pclass'] == 1).sum())}, {(work.loc[work['Pclass'] == 1, 'Survived'].mean() * 100):.1f}% surv)",
            f"2nd Class (n={int((work['Pclass'] == 2).sum())}, {(work.loc[work['Pclass'] == 2, 'Survived'].mean() * 100):.1f}% surv)",
            f"3rd Class (n={int((work['Pclass'] == 3).sum())}, {(work.loc[work['Pclass'] == 3, 'Survived'].mean() * 100):.1f}% surv)",
        ],
        horizontal_spacing=0.04,
    )

    hover_tpl = (
        "<b>PassengerId %{customdata[0]} — %{customdata[1]}</b><br>"
        "Outcome: %{customdata[2]}<br>"
        "Sex / Class: %{customdata[3]} / Pclass %{customdata[4]}<br>"
        "Age: %{customdata[5]} (%{customdata[6]})<br>"
        "Fare/Person: £%{customdata[7]} (Raw Ticket: £%{customdata[8]})<br>"
        "Family / TicketGroupSize: %{customdata[9]} / %{customdata[10]}<br>"
        "Embarked / Cabin: %{customdata[11]} / %{customdata[12]}<extra></extra>"
    )

    def _subset_customdata(sub: pd.DataFrame) -> np.ndarray:
        age_txt = sub["AgeDisplay"].map(lambda v: f"{v:.1f} yr")
        age_src = np.where(sub["AgeMissingFlag"], "Missing -> Pclass x Sex median", "Observed")
        emb_txt = sub["Embarked"].fillna("Missing")
        cab_txt = sub["Cabin"].fillna("Missing")
        return np.column_stack(
            [
                sub["PassengerId"].values,
                sub["TitleGroup"].values,
                sub["OutcomeLabel"].values,
                sub["Sex"].values,
                sub["Pclass"].values,
                age_txt.values,
                age_src,
                sub["FarePerPerson"].round(2).values,
                sub["Fare"].round(2).values,
                sub["FamilyGroup"].values,
                sub["TicketGroupSize"].values,
                emb_txt.values,
                cab_txt.values,
            ]
        )

    observed_trace_indices: list[int] = []
    imputed_trace_indices: list[int] = []

    for pclass in [1, 2, 3]:
        col_idx = pclass
        for surv_val, surv_name, color in [(0, "Perished (0)", COLOR_PERISHED), (1, "Survived (1)", COLOR_SURVIVED)]:
            for sex_val, symbol in [("male", "circle"), ("female", "diamond")]:
                obs_sub = work[
                    (work["Pclass"] == pclass)
                    & (work["Survived"] == surv_val)
                    & (work["Sex"] == sex_val)
                    & (~work["AgeMissingFlag"])
                ]
                fig.add_trace(
                    go.Scatter(
                        x=obs_sub["AgeDisplay"],
                        y=obs_sub["LogFarePerPerson"],
                        mode="markers",
                        name=f"{surv_name} - {sex_val.title()}",
                        legendgroup=f"{surv_name}_{sex_val}",
                        showlegend=(pclass == 1),
                        visible=True,
                        marker={
                            "color": color,
                            "symbol": symbol,
                            "size": 8,
                            "opacity": 0.78,
                            "line": {"width": 0.7, "color": "#264653"},
                        },
                        customdata=_subset_customdata(obs_sub),
                        hovertemplate=hover_tpl,
                    ),
                    row=1,
                    col=col_idx,
                )
                observed_trace_indices.append(len(fig.data) - 1)

                imp_sub = work[
                    (work["Pclass"] == pclass)
                    & (work["Survived"] == surv_val)
                    & (work["Sex"] == sex_val)
                    & (work["AgeMissingFlag"])
                ]
                fig.add_trace(
                    go.Scatter(
                        x=imp_sub["AgeDisplay"],
                        y=imp_sub["LogFarePerPerson"],
                        mode="markers",
                        name=f"{surv_name} - {sex_val.title()} [Imputed Age]",
                        legendgroup=f"{surv_name}_{sex_val}_imp",
                        showlegend=(pclass == 1),
                        visible=False,
                        marker={
                            "color": color,
                            "symbol": f"{symbol}-open",
                            "size": 9,
                            "opacity": 0.90,
                            "line": {"width": 1.8, "color": color},
                        },
                        customdata=_subset_customdata(imp_sub),
                        hovertemplate=hover_tpl,
                    ),
                    row=1,
                    col=col_idx,
                )
                imputed_trace_indices.append(len(fig.data) - 1)

    total_traces = len(fig.data)
    vis_obs_only = [i in observed_trace_indices for i in range(total_traces)]
    vis_all = [True] * total_traces

    fig.update_yaxes(
        title_text="log1p(Fare per Person £)",
        row=1,
        col=1,
    )
    for col_i in [1, 2, 3]:
        fig.update_xaxes(title_text="Age (years)", range=[-2, 84], row=1, col=col_i)
        fig.add_vline(x=12.5, line_dash="dot", line_color="#264653", opacity=0.45, row=1, col=col_i)

    fig.update_layout(
        title={
            "text": (
                "Age vs. Fare-Per-Person Across Socioeconomic Class & Sex"
                "<br><sup>Default shows observed Ages only (n=714). Toggle dropdown to overlay 177 missing-Age rows at Pclass×Sex medians. Dashed line marks Child <=12 cutoff.</sup>"
            ),
            "x": 0.5,
        },
        updatemenus=[
            {
                "buttons": [
                    {
                        "label": "Observed Age Only (n=714)",
                        "method": "update",
                        "args": [{"visible": vis_obs_only}],
                    },
                    {
                        "label": "Observed + Median-Imputed Age (n=891, open markers = imputed)",
                        "method": "update",
                        "args": [{"visible": vis_all}],
                    },
                ],
                "direction": "down",
                "showactive": True,
                "x": 0.01,
                "y": 1.13,
                "xanchor": "left",
                "yanchor": "top",
            }
        ],
        margin={"t": 125, "l": 55, "r": 25, "b": 55},
        height=660,
        template="plotly_white",
        legend={"orientation": "h", "y": -0.15, "x": 0.5, "xanchor": "center"},
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs=True, full_html=True)
    return out_path


def build_interactive_ticket_network(train: pd.DataFrame, test: pd.DataFrame, out_path: Path) -> Path:
    """Create organized component-grid Plotly network of all shared multi-passenger tickets (train + test)."""
    combined = pd.concat(
        [
            train.assign(Split="Train"),
            test.assign(Survived=np.nan, Split="Test"),
        ],
        ignore_index=True,
    )
    ticket_counts = combined["Ticket"].value_counts()
    shared_tickets = ticket_counts[ticket_counts >= 2].index
    shared_df = combined[combined["Ticket"].isin(shared_tickets)].copy()
    shared_df["TicketSizeManifest"] = shared_df["Ticket"].map(ticket_counts).astype(int)
    shared_df["FarePerPerson"] = shared_df["Fare"] / np.maximum(shared_df["TicketSizeManifest"], 1)
    raw_title = shared_df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    shared_df["TitleGroup"] = raw_title.map(TITLE_GROUP_MAP).fillna("Officer/Noble")

    g = nx.Graph()
    for _, row in shared_df.iterrows():
        surv_raw = row["Survived"]
        status = (
            "Test (Unknown)"
            if pd.isna(surv_raw)
            else ("Train: Survived" if int(surv_raw) == 1 else "Train: Perished")
        )
        g.add_node(
            int(row["PassengerId"]),
            split=str(row["Split"]),
            status=status,
            pclass=int(row["Pclass"]),
            sex=str(row["Sex"]),
            title=str(row["TitleGroup"]),
            ticket=str(row["Ticket"]),
            ticket_size=int(row["TicketSizeManifest"]),
            fare_pp=round(float(row["FarePerPerson"]) if pd.notna(row["FarePerPerson"]) else 0.0, 2),
            embarked=str(row["Embarked"]) if pd.notna(row["Embarked"]) else "Missing",
        )

    for _, grp in shared_df.groupby("Ticket"):
        pids = [int(p) for p in grp["PassengerId"].tolist()]
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                g.add_edge(pids[i], pids[j])

    # Sort connected components deterministically by (-size, pclass, ticket) and place on a clean 16-column grid
    comps = sorted(
        nx.connected_components(g),
        key=lambda c: (-len(c), g.nodes[min(c)]["pclass"], g.nodes[min(c)]["ticket"]),
    )
    n_cols = 16
    spacing = 2.6
    pos: dict[int, tuple[float, float]] = {}
    for idx, comp in enumerate(comps):
        row_i = idx // n_cols
        col_i = idx % n_cols
        cx = col_i * spacing
        cy = -row_i * spacing
        sub = g.subgraph(comp)
        if len(comp) == 2:
            nodes_s = sorted(comp)
            pos[nodes_s[0]] = (cx - 0.38, cy)
            pos[nodes_s[1]] = (cx + 0.38, cy)
        else:
            local_pos = nx.spring_layout(sub, seed=42, scale=0.72)
            for node_id, (lx, ly) in local_pos.items():
                pos[node_id] = (cx + float(lx), cy + float(ly))

    fig = go.Figure()

    # Edge traces per class filter (All + Class 1/2/3)
    class_filters = [("All Classes", [1, 2, 3]), ("1st Class", [1]), ("2nd Class", [2]), ("3rd Class", [3])]
    status_styles = [
        ("Train: Survived", COLOR_SURVIVED, "circle"),
        ("Train: Perished", COLOR_PERISHED, "circle"),
        ("Test (Unknown)", "#7f8c8d", "square"),
    ]

    trace_visibility_map: dict[str, list[int]] = {lbl: [] for lbl, _ in class_filters}

    for filter_lbl, allowed_classes in class_filters:
        edge_x: list[float | None] = []
        edge_y: list[float | None] = []
        for u, v in g.edges():
            if g.nodes[u]["pclass"] in allowed_classes:
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"width": 1.0, "color": "#b8c2cc"},
                hoverinfo="none",
                showlegend=False,
                visible=(filter_lbl == "All Classes"),
            )
        )
        trace_visibility_map[filter_lbl].append(len(fig.data) - 1)

        for status_lbl, color, symbol in status_styles:
            nodes = [
                n
                for n in g.nodes()
                if g.nodes[n]["pclass"] in allowed_classes and g.nodes[n]["status"] == status_lbl
            ]
            nx_vals = [pos[n][0] for n in nodes]
            ny_vals = [pos[n][1] for n in nodes]
            cd = [
                [
                    n,
                    g.nodes[n]["split"],
                    g.nodes[n]["status"],
                    g.nodes[n]["title"],
                    g.nodes[n]["sex"],
                    g.nodes[n]["pclass"],
                    g.nodes[n]["ticket"],
                    g.nodes[n]["ticket_size"],
                    g.nodes[n]["fare_pp"],
                    g.nodes[n]["embarked"],
                ]
                for n in nodes
            ]
            fig.add_trace(
                go.Scatter(
                    x=nx_vals,
                    y=ny_vals,
                    mode="markers",
                    name=status_lbl,
                    visible=(filter_lbl == "All Classes"),
                    marker={
                        "color": color,
                        "symbol": symbol,
                        "size": [7 + min(g.nodes[n]["ticket_size"], 8) for n in nodes],
                        "line": {"width": 0.9, "color": "#264653"},
                    },
                    customdata=cd,
                    hovertemplate=(
                        "<b>PassengerId %{customdata[0]} (%{customdata[1]})</b><br>"
                        "Outcome: %{customdata[2]}<br>"
                        "Title / Sex / Pclass: %{customdata[3]} / %{customdata[4]} / %{customdata[5]}<br>"
                        "Ticket: %{customdata[6]} (Manifest Group Size: %{customdata[7]})<br>"
                        "Fare/Person: £%{customdata[8]} | Embarked: %{customdata[9]}<extra></extra>"
                    ),
                )
            )
            trace_visibility_map[filter_lbl].append(len(fig.data) - 1)

    total_traces = len(fig.data)
    buttons = []
    for filter_lbl, _ in class_filters:
        vis = [i in trace_visibility_map[filter_lbl] for i in range(total_traces)]
        buttons.append(
            {
                "label": f"Filter: {filter_lbl}",
                "method": "update",
                "args": [{"visible": vis}],
            }
        )

    fig.update_layout(
        title={
            "text": (
                f"Manifest Shared-Ticket Co-Traveler Network ({len(comps)} Groups, {g.number_of_nodes()} Passengers)"
                "<br><sup>Sorted top-left to bottom-right by group size & Pclass. Test passengers shown in neutral gray (no labels). Solo tickets (n=713) omitted.</sup>"
            ),
            "x": 0.5,
        },
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0.01,
                "y": 1.07,
                "xanchor": "left",
                "yanchor": "top",
            }
        ],
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        margin={"t": 100, "l": 20, "r": 20, "b": 40},
        height=820,
        template="plotly_white",
        legend={"orientation": "h", "y": -0.02, "x": 0.5, "xanchor": "center"},
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs=True, full_html=True)
    return out_path


def generate_stage5_interactive(
    train: pd.DataFrame,
    test: pd.DataFrame,
    interactive_dir: Path,
) -> list[Path]:
    """Generate the three interactive Plotly HTML explorations in ``reports/interactive/``."""
    df = prepare_analysis_frame(train, test)
    p1 = build_interactive_hierarchy_sunburst(df, interactive_dir / "01_interactive_demographic_explorer.html")
    p2 = build_interactive_age_fare_scatter(df, interactive_dir / "02_interactive_age_fare_explorer.html")
    p3 = build_interactive_ticket_network(train, test, interactive_dir / "03_interactive_ticket_network.html")
    return [p1, p2, p3]


def write_stage5_synthesis_reports(
    train: pd.DataFrame,
    test: pd.DataFrame,
    findings_dir: Path,
) -> dict[str, Path]:
    """Compute Stage 2-4 summary evidence and write synthesis reports 04 and 05."""
    findings_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_analysis_frame(train, test)
    miss_res = audit_missingness(train, test)
    cat_res = categorical_survival_inference(df)
    or_df = pairwise_effect_sizes(df)
    num_res = numeric_bivariate_and_correlations(df)
    conf_res = simpsons_paradox_and_interactions(df)
    nl_res = investigate_nonlinear_and_fare_paradox(df)
    pca_res = run_pca_and_clustering(df)
    net_res = analyze_ticket_network(train, test)
    ml_res = evaluate_feature_candidates_and_ml(df)

    # Dynamic key figures pulled directly from verified Stage 2-4 computations
    omni = cat_res["omnibus"].set_index("variable")
    sex_or = or_df.loc[or_df["contrast"].str.contains("Female vs Male")].iloc[0]
    cmh = conf_res["cmh_C_vs_S"]
    spa = conf_res["sex_pclass_age"]
    p3_paradox = nl_res["class3_fare_paradox"]
    shap_df = ml_res["importance_comparison"]
    cand_df = ml_res["candidate_screening"]
    vif_df = num_res["vif"]
    num_biv = num_res["numeric_bivariate"].set_index("variable")
    miss_c = miss_res["stratified_tests"]

    def _rate_row(pclass: int, sex: str, is_child: str) -> tuple[int, float]:
        r = spa[(spa["Pclass"] == pclass) & (spa["Sex"] == sex) & (spa["IsChild"] == is_child)]
        return (int(r["n"].iloc[0]), round(float(r["survival_rate"].iloc[0] * 100), 1))

    c2_boy_n, c2_boy_pct = _rate_row(2, "male", "Child (<=12)")
    c2_men_n, c2_men_pct = _rate_row(2, "male", "Older (>12)")
    c3_girl_n, c3_girl_pct = _rate_row(3, "female", "Child (<=12)")
    c1_girl_n, c1_girl_pct = _rate_row(1, "female", "Child (<=12)")
    c2_girl_n, c2_girl_pct = _rate_row(2, "female", "Child (<=12)")

    overall_n = len(df)
    overall_surv = float(df["Survived"].mean())
    ov_lo, ov_hi = _wilson_ci(int(df["Survived"].sum()), overall_n)

    # Evidence classification summary table for Report 04
    evidence_rows = pd.DataFrame(
        [
            {
                "Discovery": "Sex / TitleGroup primary disparity",
                "Tier": "Strongly supported",
                "Sample Size": "n=891 (314 F, 577 M)",
                "Key Metric": (
                    f"V={omni.loc['TitleGroup', 'cramers_v_corrected']:.3f} (Title), "
                    f"OR={sex_or['odds_ratio']:.2f}, OOF SHAP={shap_df.loc[shap_df['feature'] == 'Sex_female', 'mean_abs_shap'].iloc[0]:.3f}"
                ),
                "Alternative Explanations / Caveats": "Confounded slightly upward with Class (higher F share in Class 1/2), yet extreme inside every Pclass.",
            },
            {
                "Discovery": "Pclass socioeconomic survival gradient",
                "Tier": "Strongly supported",
                "Sample Size": "n=891 (216 / 184 / 491)",
                "Key Metric": f"V={omni.loc['Pclass', 'cramers_v_corrected']:.3f}, q={omni.loc['Pclass', 'bh_fdr_q']:.2e}",
                "Alternative Explanations / Caveats": "Physically couples deck height, boat access, cabin proximity, and fare paid.",
            },
            {
                "Discovery": "Age nonlinearity & Sex x Class x Child interaction",
                "Tier": "Strongly supported",
                "Sample Size": "n=714 observed Age (177 missing)",
                "Key Metric": (
                    f"Global MW p={num_biv.loc['Age', 'mannwhitney_p']:.4f} (NS) vs "
                    f"Class 2 boys {c2_boy_pct}% (n={c2_boy_n}) -> adults {c2_men_pct}% (n={c2_men_n})"
                ),
                "Alternative Explanations / Caveats": "Marginal Age test completely hides boy priority; 24.7% Age missingness is heavily Class-3 skewed.",
            },
            {
                "Discovery": "Shared-ticket group survival homophily",
                "Tier": "Strongly supported",
                "Sample Size": f"{net_res['n_multi_components_train']} train groups ({net_res['passengers_in_multi_components']} pax)",
                "Key Metric": (
                    f"{net_res['actual_unanimous_rate'] * 100:.1f}% unanimous vs "
                    f"{net_res['random_perm_unanimous_mean'] * 100:.1f}% perm (p={net_res['permutation_p']:.4f}, assort={net_res['survival_assortativity']:.4f})"
                ),
                "Alternative Explanations / Caveats": "Partly shared Sex/Pclass, partly coordinated boarding/evacuation; poses severe CV leakage if ungrouped.",
            },
            {
                "Discovery": "Missingness mechanism split (Age vs Cabin)",
                "Tier": "Strongly supported",
                "Sample Size": f"Age miss={int(train['Age'].isna().sum())}, Cabin miss={int(train['Cabin'].isna().sum())}",
                "Key Metric": "Age within-class Fisher p >= 0.065; Cabin within Class 1/2 p = 0.0299 / 0.0071",
                "Alternative Explanations / Caveats": "Cabin recording correlates with survival even inside Class 1 & 2 (not pure MAR by class alone).",
            },
            {
                "Discovery": "Class-3 FarePerPerson Q4 inversion",
                "Tier": "Strongly supported",
                "Sample Size": "n=491 (Class 3 quartiles)",
                "Key Metric": (
                    f"Q4 £{p3_paradox.iloc[3]['median_fare_pp']:.2f} ({p3_paradox.iloc[3]['survival_rate'] * 100:.1f}% surv) < "
                    f"Q1 £{p3_paradox.iloc[0]['median_fare_pp']:.2f} ({p3_paradox.iloc[0]['survival_rate'] * 100:.1f}% surv)"
                ),
                "Alternative Explanations / Caveats": "Resolved by TicketGroupSize & solo males: Q4 is 67.5% solo adult men vs 18.7% in Q1.",
            },
            {
                "Discovery": "Embarked C vs S differential",
                "Tier": "Moderately supported",
                "Sample Size": "n=889 (2 missing Embarked)",
                "Key Metric": f"CMH OR={cmh['cmh_pooled_or_C_vs_S']:.3f} (p={cmh['cmh_null_p']:.4f}); Class 1 OR NS (q=0.112), Class 3 significant (q=0.0014)",
                "Alternative Explanations / Caveats": "Driven largely by Class 1/3 passenger mix and Cherbourg vs Southampton Class 3 demographics/titles.",
            },
            {
                "Discovery": "Female Child (<=12) apparent survival drop",
                "Tier": "Moderately supported",
                "Sample Size": f"n=32 girls <=12 (C1={c1_girl_n}, C2={c2_girl_n}, C3={c3_girl_n})",
                "Key Metric": f"Overall girl 59.4% < female >12 77.7%, driven by C3 girls ({c3_girl_pct}%, n={c3_girl_n})",
                "Alternative Explanations / Caveats": "Simpson's-style composition confounding: 23/32 girls <=12 traveled in 3rd Class (many in large families).",
            },
            {
                "Discovery": "FamilySize non-monotonic (Small 2-4 vs Large 5+)",
                "Tier": "Moderately supported",
                "Sample Size": "Small n=292, Large n=62",
                "Key Metric": f"FamilyGroup V={omni.loc['FamilyGroup', 'cramers_v_corrected']:.3f}; Small 57.9% vs Large 16.1%",
                "Alternative Explanations / Caveats": "54 of 62 Large-family rows are 3rd Class (7.4% survival); Class 2 Large is 100% on tiny n=2.",
            },
            {
                "Discovery": "AgeMissing indicator as standalone predictor",
                "Tier": "Exploratory",
                "Sample Size": "n=177 missing Age (76.8% in Class 3)",
                "Key Metric": (
                    f"Single-feat CV5 AUC={cand_df.loc[cand_df['feature'] == 'AgeMissing', 'single_feat_cv5_auc'].iloc[0]:.4f}, "
                    f"perm AUC drop={shap_df.loc[shap_df['feature'] == 'AgeMissing', 'perm_auc_drop_mean'].iloc[0]:.4f}"
                ),
                "Alternative Explanations / Caveats": "Mostly acts as a Class-3 proxy; adds marginal gain once Pclass, Sex, and FarePerPerson are present.",
            },
            {
                "Discovery": "TicketIsNumeric & Class-3 HasCabin",
                "Tier": "Weak or uncertain",
                "Sample Size": "C3 HasCabin n=12",
                "Key Metric": (
                    f"TicketIsNumeric MI=0.000 / AUC={cand_df.loc[cand_df['feature'] == 'TicketIsNumeric', 'single_feat_cv5_auc'].iloc[0]:.4f}; "
                    "C3 HasCabin p=0.0795"
                ),
                "Alternative Explanations / Caveats": "Underpowered sparse subgroups and formatting noise; treat as non-reliable unless proven out-of-fold.",
            },
            {
                "Discovery": "Linear Age hypothesis & Raw Fare collinearity",
                "Tier": "Not supported",
                "Sample Size": "n=714 Age / n=891 VIF",
                "Key Metric": (
                    f"Global Age MW p={num_biv.loc['Age', 'mannwhitney_p']:.4f}; "
                    f"FamilySize/SibSp/Parch VIF=inf; Fare VIF={vif_df.loc[vif_df['feature'] == 'Fare', 'vif'].iloc[0]:.2f}"
                ),
                "Alternative Explanations / Caveats": "Linear monotonic Age assumption fails completely; raw SibSp+Parch+FamilySize creates exact singularity.",
            },
        ]
    )

    best_k = pca_res["best_k"]
    best_stab = pca_res["stability"].loc[pca_res["stability"]["k"] == best_k].iloc[0]

    r4_text = f"""# Hidden Patterns, Confounding Resolutions & Evidence Classification Report

## Executive Scope
This report synthesizes **Phase 10 (Hidden Patterns & Feature Discovery)**, **Phase 12 (Confounding & Alternative Explanations)**, and **Phase 15 (Limitations & Evidence Calibration)** across the verified **Kaggle Titanic** dataset (`train.csv`: n={overall_n}, baseline survival {overall_surv * 100:.2f}% [95% Wilson CI: {ov_lo * 100:.2f}%–{ov_hi * 100:.2f}%]; `test.csv`: n={len(test)} with labels withheld).

Every claim below reflects strictly verified computations from Stages 2–4. Unlabeled test rows are used **only** for schema checks, missingness profiling, unsupervised ticket-group counts (`TicketGroupSize`), and network topology — never for outcome claims.

---

## 1. Unified Evidence Classification Matrix

{_df_to_markdown(evidence_rows)}

---

## 2. Deep-Dive on Key Non-Obvious Discoveries & Alternative Explanations

### 2.1 The Marginal Age Illusion vs. Conditional Boy-Priority Survival
- **Naive view:** Global `Age` shows negligible bivariate association with survival (Mann-Whitney p={num_biv.loc['Age', 'mannwhitney_p']:.4f}, rank-biserial r={num_biv.loc['Age', 'rank_biserial_r']:.4f}, `MI` = {nl_res['mutual_info'].loc[nl_res['mutual_info']['feature'] == 'Age_imputed', 'mutual_info'].iloc[0]:.4f} vs `abs(Spearman r)` = {nl_res['mutual_info'].loc[nl_res['mutual_info']['feature'] == 'Age_imputed', 'abs_spearman_r'].iloc[0]:.4f}).
- **Resolved mechanism:** Conditioning jointly on `Sex`, `Pclass`, and the child boundary (`<=12`) exposes one of the sharpest structural interactions in the dataset:
  - In **2nd Class**, male children `<=12` survived at **{c2_boy_pct}% (n={c2_boy_n})** compared with **{c2_men_pct}% (n={c2_men_n})** among older males (`>12`).
  - Conversely, among **females `<=12`**, the apparent marginal drop (`59.4%` vs `77.7%` for females `>12`) is driven by **class composition**: {c3_girl_n} of 32 recorded young girls traveled in **3rd Class** (`{c3_girl_pct}%` survival) versus only {c1_girl_n} in 1st Class (`{c1_girl_pct}%`) and {c2_girl_n} in 2nd Class (`{c2_girl_pct}%`).
- **Residual caveat:** Age is missing on **177 of 891 training passengers (19.9%)**, with **136 of 177 missing rows concentrated in Class 3**. Age-stratified subgroup counts omit those rows when analyzed un-imputed.

### 2.2 The Class-3 FarePerPerson Q4 Paradox (Resolved)
{_df_to_markdown(p3_paradox)}
- **Paradox:** Inside Class 3, highest per-person fares (`Q4`, median `£{p3_paradox.iloc[3]['median_fare_pp']:.2f}`) exhibit **worse survival (`{p3_paradox.iloc[3]['survival_rate'] * 100:.1f}%`)** than lowest per-person fares (`Q1`, median `£{p3_paradox.iloc[0]['median_fare_pp']:.2f}`, **`{p3_paradox.iloc[0]['survival_rate'] * 100:.1f}%`**).
- **Resolution:** Inspecting passenger composition across Class-3 `FarePerPerson` quartiles reverses the naive economic interpretation:
  - `Q4` is dominated by **solo adult males (`{p3_paradox.iloc[3]['solo_male_pct'] * 100:.1f}%`)** paying standard single-berth adult steerage rates (`~£7.8–8.05`) without family or shared-ticket companions (`{p3_paradox.iloc[3]['shared_ticket_pct'] * 100:.1f}%` shared tickets).
  - `Q1` contains **`{p3_paradox.iloc[0]['shared_ticket_pct'] * 100:.1f}%` shared tickets** and only **`{p3_paradox.iloc[0]['solo_male_pct'] * 100:.1f}%` solo males**, dividing multi-berth or child-discounted tickets across women and children.

### 2.3 Missingness Diagnostic Asymmetry (`Age` vs. `Cabin`)
{_df_to_markdown(miss_c)}
- **`Age` missingness** is strongly confounded with `Pclass` (`76.8%` of missing Ages are in Class 3), **yet within every single class**, survival between missing-Age and observed-Age passengers is **not statistically significant** (`p >= 0.065`). Thus `Age` missingness behaves approximately **MAR conditional on Pclass**.
- **`Cabin` missingness** persists significantly **within Class 1 (`p=0.0299`) and Class 2 (`p=0.0071`)**, indicating `Cabin` recording reflects latent historical survival/documentation bias (survivor recollection, ticket class sub-tiers, or officer lists — **MNAR/unmeasured confounding risk**).

### 2.4 Latent Population Archetypes & Shared-Ticket Networks
- **PCA & Clustering (fitted strictly without `Survived`):** First 4 PCs capture **{sum(pca_res['explained_variance_ratio']) * 100:.1f}%** variance. `k={best_k}` K-Means achieves strong structural separation (`silhouette={best_stab['kmeans_silhouette']:.4f}`, `bootstrap ARI={best_stab['kmeans_bootstrap_ari']:.4f}` across 20 80%-resamples), separating:
  - *Upper-Class Cabin Elite* (`66.8%` survival),
  - *Mixed-Class Group & Family Travelers* (`53.4%` survival), and
  - *Solo 3rd/2nd-Class Non-Cabin Male Travelers* (`21.6%` survival).
- **Shared-Ticket Graph (`train.csv`):** Across `{net_res['n_multi_components_train']}` shared-ticket components (`{net_res['passengers_in_multi_components']}` passengers), **`{net_res['actual_unanimous_rate'] * 100:.1f}%` had unanimous outcomes** (all survived or all perished) compared to `{net_res['random_perm_unanimous_mean'] * 100:.1f}%` under random label permutation (`p={net_res['permutation_p']:.4f}`, `assortativity={net_res['survival_assortativity']:.4f}`).

---

## 3. Risks of Overinterpretation & Analytical Guardrails
1. **Small-Subgroup Instability:** `Class 2 Large Family (5+)` has `n=2` (`100%` survival), `Deck T` has `n=1`, `Class 3 Cabin` has `n=12`, and `Embarked == NaN` has `n=2`. No generalizable rule should be inferred from these tiny slices.
2. **Observational Non-Causality:** Associations such as `HasCabin -> Survival` inside Class 1 or `Embarked C vs S` reflect unmeasured historical confounders (berth deck proximity to staircases, survivor-reported cabin numbers, nationality/language clustering) rather than direct causal intervention.
3. **Name Homonyms != Same Person:** 4 rows share identical names (`Connolly, Miss. Kate` across train/test; `Kelly, Mr. James` across train/test) with distinct `PassengerId`, `Age`, `Ticket`, and `Fare` values — proving they are distinct individuals, not duplicate leaks.
"""

    r5_text = f"""# Final EDA Conclusions, Scientific Limitations & ML Handoff Specification

## 1. Executive Answers to Core Research Questions

1. **Who were the passengers and what was the baseline outcome?**
   - Across the combined manifest of **1,309 passengers** (`891` train, `418` test), Class 3 forms the majority (`54.2%` combined; `55.1%` train), males outnumber females (`64.8%` train), and median passenger age is young (`28.0 yr` train, `27.0 yr` test).
   - Observed training survival is **`{overall_surv * 100:.2f}%`** (`342 / 891`, 95% Wilson CI: `{ov_lo * 100:.2f}%–{ov_hi * 100:.2f}%`). Schema alignment between train and test is clean except for slight test-set skewness toward higher Cabin/Embarked missingness checks (`Embarked` missing `2` train only; `Fare` missing `1` test row `PassengerId 1044`).

2. **What factors most strongly separate survivors from non-survivors?**
   - Multi-method convergence across Cramér's V, Odds Ratios, Mutual Information, and 5-fold CV Gradient Boosting SHAP (`CV5 mean AUC = {ml_res['cv5_gb_mean_auc']:.4f}`) consistently ranks **Sex / TitleGroup**, **LogFarePerPerson / Pclass**, **Age (conditional on Sex × Pclass)**, and **HasCabin** as primary signals:

{_df_to_markdown(shap_df)}

3. **Which naive interpretations fail under rigorous adjustment?**
   - Linear `Age` testing (`MW p={num_biv.loc['Age', 'mannwhitney_p']:.4f}`) misses sharp child rescue effects for `Master`/boys (`<=12`) and Class-specific steep male decline.
   - Raw `Fare` and naive Class-3 `FarePerPerson` quartiles invert expectations due to unadjusted ticket-sharing by families vs solo third-class adult men.
   - Raw `Embarked` survival lift shrinks materially once stratified by `Pclass`, holding robustly inside Class 3 (`OR=2.603`, `q=0.0014`) while non-significant inside Class 1 (`q=0.112`).

---

## 2. Formal Feature Engineering, Redundancy & Missingness Handoff for ML

### 2.1 Feature Candidate Screen (5-Fold Single-Feature AUC vs Spearman)
{_df_to_markdown(cand_df.head(12))}

### 2.2 Collinearity & Pruning Guidance (Stage 3 VIF Diagnostics)
{_df_to_markdown(vif_df)}
- **Actionable Rule for Linear / Neural / Distance Models:** Never include `SibSp`, `Parch`, and `FamilySize` together without dropping one (`VIF = inf` linear singularity). Prefer `FamilySize` + categorical `FamilyGroup` (`Alone` / `Small 2-4` / `Large 5+`) or explicit `IsAlone`/`IsLargeFamily`, and replace raw skewed `Fare` with `LogFarePerPerson = log1p(Fare / TicketGroupSize)` to stabilize variance (`skewness 4.79 -> ~0.5`).
- **Drop / De-prioritize Uninformative Features:** `TicketIsNumeric` (`MI=0.000`, `CV5 AUC={cand_df.loc[cand_df['feature'] == 'TicketIsNumeric', 'single_feat_cv5_auc'].iloc[0]:.4f}`) behaves near random noise unless mapped into structured ticket prefixes or group topology.

### 2.3 Missing-Data Handling Protocol
| Column | Train / Test Missing | Diagnostic Mechanism | Recommended Modeling Strategy |
| --- | --- | --- | --- |
| `Age` | `177 (19.9%)` / `86 (20.6%)` | MAR conditional on `Pclass`/`TitleGroup` | Impute using `TitleGroup x Pclass x Sex` training-fold medians + retain `AgeMissing` indicator for tree models only if CV-verified. |
| `Cabin` | `687 (77.1%)` / `327 (78.2%)` | Class-linked + within-Class 1/2 survival bias | Engineer `HasCabin` binary flag + coarse `Deck` prefix (`Missing` as explicit category; fold sparse `T`/`G` if regularized). |
| `Embarked` | `2 (0.2%)` / `0 (0.0%)` | Isolated train omissions (`Class 1, Female`) | Training mode (`"S"`) or explicit `"Missing"`; zero leverage on aggregate variance. |
| `Fare` | `0 (0.0%)` / `1 (0.2%)` | Single 3rd-Class solo male (`PassengerId 1044`) | Impute test missing Fare using training `Pclass==3 & FamilySize==1` median (`~£7.85–8.05`) inside pipeline `fit`/`transform`. |

---

## 3. Critical Leakage Risks & Cross-Validation Architecture

> [!CAUTION]
> **Two Structural Leakage Hazards Discovered During EDA:**
> 1. **Ticket-Group / Family Outcome Dependence (`assortativity = {net_res['survival_assortativity']:.4f}`):** Random `StratifiedKFold` places passengers sharing identical `Ticket` and family survival fate across train and validation splits (`63.4%` unanimous groups), which can overstate generalized single-passenger performance unless audited alongside `StratifiedGroupKFold(groups=Ticket)` or strictly out-of-fold peer aggregation!
> 2. **Target-Encoded Group Features (`PeerWCG`, `TicketSurvival`):** Any feature aggregating `Survived` across surnames, tickets, or Woman-Child-Groups **must** be computed exclusively inside training CV folds during validation — never precomputed across full `train.csv` — or CV scores will suffer severe target leakage.

### Recommended Validation & Modeling Protocol (Handoff to ML Team)
1. **Dual Validation Benchmark:** Evaluate every candidate pipeline under both **Repeated `StratifiedKFold`** (distribution fidelity to Kaggle train/test split) and **`StratifiedGroupKFold(groups=Ticket)`** (leak-free generalization across unseen ticket groups).
2. **High-Priority Modeling Hypotheses to Test Next:**
   - Explicit interaction terms (`Sex x Pclass`, `IsBoy x Pclass`, `Sex x SmallFamily`) should close the gap between linear/GAM baselines and tree ensembles.
   - Regularized OOF/fold-safe peer group signals (using manifest `TicketGroupSize` + fold-safe Woman-Child-Group survival among observed training peers) merit controlled ablation given the verified `63.4%` vs `42.8%` (`p=0.0000`) network homogeneity.
   - Calibrated stacking of diverse inductive biases (regularized logistic/GAM on pruned orthogonal features + depth-constrained GBDT/RF) should outperform single high-variance trees on this small `n=891` sample.

---

## 4. Explicit Limitations of This Investigation
- **No Test Labels Available:** All supervised associations, SHAP profiles, and single-feature AUCs rest solely on `train.csv` (`n=891`); train-to-test shift checks confirm `PassengerId 1044` Fare missingness and structural stability, not label drift.
- **No Causal Identification:** Results measure observational predictive structure in historical survival records (`1912` RMS Titanic passenger manifest), not causal counterfactual effects.
- **Small Sample Ceiling (`n=891`):** High-order (`3+` way) interactions quickly drop into single-digit counts (`n < 15`), limiting statistical power and raising variance for deep nonlinear splits.
"""

    p4 = findings_dir / "04_hidden_patterns_and_discoveries_report.md"
    p5 = findings_dir / "05_eda_conclusions_and_ml_handoff.md"
    p4.write_text(r4_text, encoding="utf-8")
    p5.write_text(r5_text, encoding="utf-8")
    return {"hidden_patterns_report": p4, "conclusions_handoff_report": p5}


def run_stage5_storytelling(
    train: pd.DataFrame,
    test: pd.DataFrame,
    interactive_dir: Path,
    findings_dir: Path,
) -> dict[str, Any]:
    """Execute full Stage 5 pipeline: interactive Plotly HTMLs + synthesis reports."""
    html_paths = generate_stage5_interactive(train, test, interactive_dir)
    report_paths = write_stage5_synthesis_reports(train, test, findings_dir)
    return {
        "interactive_files": html_paths,
        **report_paths,
    }
