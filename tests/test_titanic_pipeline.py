"""Automated unit, zero-leakage, data contract, and submission regression tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import titanic_pipeline as tp


@pytest.fixture(scope="module")
def datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = tp.ProjectPaths.discover(PROJECT_ROOT)
    return tp.load_datasets(paths)


def test_dataset_contracts_and_zero_duplicates(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, test, gender_sub = datasets
    assert train.shape == (891, 12)
    assert test.shape == (418, 11)
    assert gender_sub.shape == (418, 2)
    assert train.duplicated().sum() == 0
    assert test.duplicated().sum() == 0
    assert len(set(train["PassengerId"]) & set(test["PassengerId"])) == 0
    assert (test["PassengerId"].values == gender_sub["PassengerId"].values).all()
    assert set(train["Survived"].unique()) == {0, 1}


def test_feature_engineering_edge_cases_and_pruned_columns(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, test, _ = datasets
    ticket_counts, cohort_counts = tp.build_manifest_lookup_maps(train, test)
    fe = tp.TitanicFeatureEngineer(
        ticket_counts_map=ticket_counts,
        cohort_counts_map=cohort_counts,
        add_wcg_signal=False,
    )
    y = train["Survived"].values
    fe.fit(train, y)
    transformed_test = fe.transform(test)

    # Confirm noisy NameLen remains dropped
    assert "NameLen" not in transformed_test.columns
    # Confirm zero missing values remain after fold-fitted hierarchical imputation
    assert not transformed_test.isna().any().any()

    # Verify unseen test title 'Dona' maps to 'Noble'
    dona_mask = test["Name"].str.contains("Dona\\.")
    assert dona_mask.sum() == 1
    assert transformed_test.loc[dona_mask, "Title"].iloc[0] == "Noble"

    # Verify Deck 'T' in train maps to 'Rare_Deck'
    transformed_train = fe.transform(train)
    t_cabin_mask = train["Cabin"].fillna("").str.startswith("T")
    assert t_cabin_mask.sum() == 1
    assert transformed_train.loc[t_cabin_mask, "Deck"].iloc[0] == "Rare_Deck"

    # Verify FarePerPerson math
    idx = 0
    expected_fpp = transformed_train.loc[idx, "Fare"] / max(
        transformed_train.loc[idx, "TicketGroupSize"], 1.0
    )
    assert transformed_train.loc[idx, "FarePerPerson"] == pytest.approx(expected_fpp)


def test_loo_peer_wcg_zero_self_or_validation_leakage(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, test, _ = datasets
    ticket_counts, cohort_counts = tp.build_manifest_lookup_maps(train, test)

    # Pick a subset split where some WomanOrBoy passengers share tickets in train_fold
    train_fold = train.iloc[:700].copy()
    val_fold = train.iloc[700:].copy()
    y_fold = train_fold["Survived"].values.copy()

    fe_a = tp.TitanicFeatureEngineer(
        ticket_counts_map=ticket_counts,
        cohort_counts_map=cohort_counts,
        add_wcg_signal=True,
    ).fit(train_fold, y_fold)

    # Validation and test IDs must never appear in fit_wcb_y_by_pid_
    assert set(val_fold["PassengerId"]).isdisjoint(fe_a.fit_wcb_y_by_pid_.keys())
    assert set(test["PassengerId"]).isdisjoint(fe_a.fit_wcb_y_by_pid_.keys())

    # Pick a WomanOrBoy passenger in a multi-person ticket inside train_fold and flip ONLY their label
    wcb_pids = list(fe_a.fit_wcb_y_by_pid_.keys())
    target_pid = wcb_pids[0]
    row_pos = int(np.where(train_fold["PassengerId"].values == target_pid)[0][0])

    # Keep prior constant by choosing a WomanOrBoy passenger whose flipped label leaves fold prior tiny-shifted,
    # OR better: verify the exact LOO sum/count exclusion directly on a multi-member ticket passenger.
    out_a = fe_a.transform(train_fold.iloc[[row_pos]])

    y_flipped = y_fold.copy()
    y_flipped[row_pos] = 1 - y_flipped[row_pos]
    fe_b = tp.TitanicFeatureEngineer(
        ticket_counts_map=ticket_counts,
        cohort_counts_map=cohort_counts,
        add_wcg_signal=True,
    ).fit(train_fold, y_flipped)
    out_b = fe_b.transform(train_fold.iloc[[row_pos]])

    # Any tiny delta can only come from 1/700 shift in global fold prior, NOT self-ticket sum.
    # For a passenger with no other changes, difference in numerator due to self is strictly 0.
    prior_delta = abs(fe_a.prior_mean_ - fe_b.prior_mean_)
    assert abs(out_a["PeerWCG_Rate"].iloc[0] - out_b["PeerWCG_Rate"].iloc[0]) <= prior_delta + 1e-12


def test_submission_invariants_and_parity(
    datasets: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    _, test, _ = datasets
    sub_path = PROJECT_ROOT / "submission.csv"
    final_copy = PROJECT_ROOT / "outputs" / "submission_final.csv"
    assert sub_path.exists()
    assert final_copy.exists()

    sub = pd.read_csv(sub_path)
    sub_copy = pd.read_csv(final_copy)
    assert list(sub.columns) == ["PassengerId", "Survived"]
    assert len(sub) == 418
    assert not sub.isna().any().any()
    assert (sub["PassengerId"].values == test["PassengerId"].values).all()
    assert set(sub["Survived"].unique()).issubset({0, 1})
    assert pd.api.types.is_integer_dtype(sub["Survived"])
    assert sub.equals(sub_copy)
