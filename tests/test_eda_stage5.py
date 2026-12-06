"""Unit tests for Stage 5 interactive Plotly dashboards and synthesis reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.eda.interactive_and_story import run_stage5_storytelling


def _load_real_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(__file__).resolve().parent.parent
    return pd.read_csv(root / "train.csv"), pd.read_csv(root / "test.csv")


def test_stage5_interactive_and_reports_generation(tmp_path: Path) -> None:
    """Verify all 3 interactive HTMLs and 2 synthesis reports build without errors or data leakage."""
    train, test = _load_real_data()
    train_before = train.copy(deep=True)
    test_before = test.copy(deep=True)

    interactive_dir = tmp_path / "interactive"
    findings_dir = tmp_path / "findings"

    out = run_stage5_storytelling(
        train=train,
        test=test,
        interactive_dir=interactive_dir,
        findings_dir=findings_dir,
    )

    # Raw input invariance
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(test, test_before)

    # Three offline-ready Plotly HTML artifacts
    html_paths: list[Path] = out["interactive_files"]
    assert len(html_paths) == 3
    for p in html_paths:
        assert p.exists()
        text = p.read_text(encoding="utf-8")
        assert len(text) > 100_000
        assert "plotly" in text.lower()

    # Check network HTML preserves test anonymity
    net_html = (interactive_dir / "03_interactive_ticket_network.html").read_text(encoding="utf-8")
    assert "Test (Unknown)" in net_html

    # Two Stage 5 reports with all required evidence tiers & leakage guardrails
    r4 = out["hidden_patterns_report"].read_text(encoding="utf-8")
    r5 = out["conclusions_handoff_report"].read_text(encoding="utf-8")

    for tier in [
        "Strongly supported",
        "Moderately supported",
        "Exploratory",
        "Weak or uncertain",
        "Not supported",
    ]:
        assert tier in r4

    assert "Class-3 FarePerPerson" in r4
    assert "StratifiedGroupKFold" in r5
    assert "PeerWCG" in r5
    assert "VIF" in r5
