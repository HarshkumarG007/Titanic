"""Unit and integrity tests for Stage 2 EDA data quality & univariate modules."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eda.data_quality import (
    audit_duplicates_and_anomalies,
    audit_missingness,
    audit_outliers_iqr,
    compute_univariate_profiles,
    profile_structure,
)


def test_stage2_structure_and_zero_mutation() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")
    sub = pd.read_csv(PROJECT_ROOT / "gender_submission.csv")
    train_copy = train.copy()

    struct = profile_structure(train, test, sub)
    assert struct["schema_consistent"] is True
    assert struct["pid_disjoint"] is True
    assert struct["test_sub_pid_aligned"] is True
    assert train.equals(train_copy)


def test_stage2_missingness_and_anomalies() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")

    miss = audit_missingness(train, test)
    assert miss["age_miss_total"] == 177
    assert miss["age_miss_pclass3_count"] == 136
    assert len(miss["stratified_tests"]) == 6

    anom = audit_duplicates_and_anomalies(train, test)
    assert anom["train_exact_duplicates"] == 0
    assert anom["test_exact_duplicates"] == 0
    assert anom["repeated_names_count"] == 4
    assert anom["zero_fare_train_count"] == 15
    assert anom["test_only_titles"] == ["Dona"]


def test_stage2_outliers_and_univariate_profiles() -> None:
    train = pd.read_csv(PROJECT_ROOT / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "test.csv")

    outliers = audit_outliers_iqr(train, test)
    assert len(outliers) == 10

    uni = compute_univariate_profiles(train, test)
    assert set(uni["numeric"]["variable"]) == {
        "Age", "Fare", "FarePerPerson", "SibSp", "Parch", "FamilySize", "TicketGroupSize"
    }
    assert set(uni["categorical"]["variable"]) == {
        "Survived", "Pclass", "Sex", "Embarked", "HasCabin", "Deck", "Title"
    }
