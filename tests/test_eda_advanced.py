"""Unit and integrity tests for Stage 4 advanced discovery module."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eda.multivariate_discovery import (
    analyze_ticket_network,
    evaluate_feature_candidates_and_ml,
    investigate_nonlinear_and_fare_paradox,
    run_pca_and_clustering,
)
from src.eda.relationship_analysis import prepare_analysis_frame


def test_stage4_nonlinear_pca_and_network() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")
    df = prepare_analysis_frame(train, test)

    nl = investigate_nonlinear_and_fare_paradox(df)
    assert len(nl["mutual_info"]) == 15
    assert len(nl["class3_fare_paradox"]) == 4

    pca_res = run_pca_and_clustering(df)
    assert pca_res["best_k"] >= 3
    assert pca_res["cluster_profiles"]["n"].sum() == 891

    net = analyze_ticket_network(train, test)
    assert net["n_nodes"] == 891
    assert net["actual_unanimous_rate"] > net["random_perm_unanimous_mean"]


def test_stage4_ml_attribution_and_oof_shap() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")
    df = prepare_analysis_frame(train, test)

    ml = evaluate_feature_candidates_and_ml(df)
    assert ml["cv5_gb_mean_auc"] >= 0.84
    assert ml["shap_oof"].shape == (891, 10)
    assert len(ml["candidate_screening"]) == 16
