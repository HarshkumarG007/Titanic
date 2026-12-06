"""Unit and statistical invariant tests for Stage 3 EDA relationship analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eda.relationship_analysis import (
    categorical_survival_inference,
    numeric_bivariate_and_correlations,
    pairwise_effect_sizes,
    prepare_analysis_frame,
    simpsons_paradox_and_interactions,
)


def test_stage3_categorical_inference_and_fdr() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")
    train_copy = train.copy()

    df = prepare_analysis_frame(train, test)
    assert train.equals(train_copy)

    cat_res = categorical_survival_inference(df)
    omni = cat_res["omnibus"]
    assert (omni["bh_fdr_q"] >= omni["p_value"] - 1e-12).all()
    assert omni.loc[omni["variable"] == "Sex", "fdr_significant"].iloc[0]

    rates = cat_res["category_rates"]
    assert (rates["wilson_95_low"] <= rates["survival_rate"]).all()
    assert (rates["survival_rate"] <= rates["wilson_95_high"]).all()


def test_stage3_odds_ratios_bootstrap_and_confounding() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")
    df = prepare_analysis_frame(train, test)

    or_df = pairwise_effect_sizes(df)
    assert len(or_df) == 15
    assert (or_df["or_95_low"] <= or_df["odds_ratio"]).all()
    assert (or_df["odds_ratio"] <= or_df["or_95_high"]).all()

    num_res = numeric_bivariate_and_correlations(df, random_state=42, n_boot=200)
    assert (num_res["numeric_bivariate"]["bh_fdr_q"] >= num_res["numeric_bivariate"]["mannwhitney_p"] - 1e-12).all()
    assert len(num_res["vif"]) == 8

    conf = simpsons_paradox_and_interactions(df)
    assert "cmh_pooled_or_C_vs_S" in conf["cmh_C_vs_S"]
    assert len(conf["fare_within_pclass"]) == 12
