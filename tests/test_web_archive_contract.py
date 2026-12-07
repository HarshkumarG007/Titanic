"""Contract and Python-vs-TypeScript mathematical parity tests for the Atlantic Archive web payload."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd

from src.eda.export_web_archive import ARCHIVE_SCHEMA_VERSION, build_web_archive_payload

ROOT = Path(__file__).resolve().parent.parent


def test_web_archive_json_contract_and_integrity() -> None:
    """Verify compiled JSON preserves raw datasets, distinguishes test split, and passes schema checks."""
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    payload = build_web_archive_payload(train, test)

    assert payload["schema_version"] == ARCHIVE_SCHEMA_VERSION
    scope = payload["dataset_scope"]
    assert scope["train_labeled_n"] == 891
    assert scope["test_unlabeled_n"] == 418
    assert scope["test_labels_available"] is False
    assert scope["survived_n"] == 342
    assert scope["perished_n"] == 549
    assert len(payload["records"]) == 891
    assert len(payload["test_records"]) == 418
    assert all(r["survived"] in (0, 1) and r["name"] and r["ticket"] for r in payload["records"])
    assert all(r["survived"] is None for r in payload["test_records"])
    assert "combined Kaggle competition dataset partitions" in scope["historical_scope_note"]
    assert "not a directly demonstrated causal mechanism" in payload["presets"][0]["narrative"]

    # Stage 6 investigation sections & claim-verification completeness
    stage6_keys = [
        "human_divide",
        "age_paradox",
        "family_and_networks",
        "fare_paradox",
        "hidden_structure",
        "missing_evidence",
    ]
    for key in stage6_keys:
        assert "claim_verification" in payload[key]
        cv = payload[key]["claim_verification"]
        for req in ("claim", "falsification_attempt", "verdict", "denominator", "effect_size", "uncertainty"):
            assert cv[req]
    assert len(payload["human_divide"]["cells"]) == 6
    assert math.isclose(payload["age_paradox"]["age_abs_spearman"], 0.0526, abs_tol=1e-3)
    assert "stratified_perm_unanimous_mean" in payload["family_and_networks"]["network_metrics"]
    assert "cmh_C_vs_S_pclass_sex" in payload["hidden_structure"]
    assert "cmh_age_pclass_sex" in payload["missing_evidence"]
    assert "cmh_cabin_pclass_sex" in payload["missing_evidence"]
    assert payload["missing_evidence"]["test_omissions"]["n_test"] == 418
    assert set(payload["final_verdict"].keys()) == {"established", "plausible_context", "refuted_or_unresolved"}

    # Missingness transparency checks
    pop = payload["chapter01_population"]
    assert pop["age_stats"]["observed_n"] == 714
    assert pop["age_stats"]["missing_n"] == 177
    missing_bins = [b for b in pop["age_bins"] if b["is_missing_bin"]]
    assert len(missing_bins) == 1
    assert missing_bins[0]["n"] == 177
    assert any(item["key"] == "Missing" and item["n"] == 2 for item in pop["embarked"])

    # Disk JSONs (full v1, SSR core_v2, and public manifest_v2) stay synchronized
    disk_path = ROOT / "web" / "src" / "data" / "atlantic_archive_v1.json"
    core_path = ROOT / "web" / "src" / "data" / "atlantic_archive_core_v2.json"
    manifest_path = ROOT / "web" / "public" / "data" / "passenger_manifest_v2.json"
    assert disk_path.exists()
    assert core_path.exists()
    assert manifest_path.exists()
    disk_payload = json.loads(disk_path.read_text(encoding="utf-8"))
    core_payload = json.loads(core_path.read_text(encoding="utf-8"))
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk_payload["schema_version"] == payload["schema_version"]
    assert disk_payload["dataset_scope"] == payload["dataset_scope"]
    assert disk_payload["records"] == payload["records"]
    assert disk_payload["test_records"] == payload["test_records"]
    assert core_payload["schema_version"] == payload["schema_version"]
    assert len(core_payload["records"]) == 891
    assert "test_records" not in core_payload
    assert len(manifest_payload["records"]) == 891
    assert len(manifest_payload["test_records"]) == 418
    assert all(r["survived"] is None for r in manifest_payload["test_records"])


def test_typescript_statistics_exact_parity_against_python() -> None:
    """Execute web/src/lib/statistics.ts in Node and assert numerical parity against SciPy & statsmodels."""
    disk_path = ROOT / "web" / "src" / "data" / "atlantic_archive_v1.json"
    payload = json.loads(disk_path.read_text(encoding="utf-8"))

    ts_script = """
    import fs from 'node:fs';
    import { filterRecords, compareCohorts, summarizeCohort } from './web/src/lib/statistics.ts';

    const data = JSON.parse(fs.readFileSync('./web/src/data/atlantic_archive_v1.json', 'utf8'));
    const allSummary = summarizeCohort(data.records);
    const presetChecks = data.presets.map((p) => {
      const a = filterRecords(data.records, p.groupA.filters);
      const b = filterRecords(data.records, p.groupB.filters);
      const cmp = compareCohorts(a, b);
      return { id: p.id, cmp };
    });
    const overlapCmp = compareCohorts(
      filterRecords(data.records, { pclass: '1' }),
      filterRecords(data.records, { sex: 'female' })
    );
    const emptyCmp = compareCohorts(
      filterRecords(data.records, { pclass: '2', embarked: 'Missing' }),
      filterRecords(data.records, { sex: 'male' })
    );
    console.log(JSON.stringify({ allSummary, presetChecks, overlapCmp, emptyCmp }));
    """
    proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", ts_script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # Baseline CI parity (< 1e-6 vs Python compiler rounding)
    base_ci = payload["dataset_scope"]["overall_wilson_95_ci"]
    assert math.isclose(out["allSummary"]["wilsonLow"], base_ci[0], abs_tol=1e-6)
    assert math.isclose(out["allSummary"]["wilsonHigh"], base_ci[1], abs_tol=1e-6)

    # Exact parity on all 5 statistical presets (including Haldane-Anscombe 9/9 vs 6/90 zero cell)
    preset_by_id = {p["id"]: p for p in payload["presets"]}
    for item in out["presetChecks"]:
        py_v = preset_by_id[item["id"]]["python_verified"]
        cmp_ts = item["cmp"]
        assert cmp_ts["groupA"]["n"] == py_v["n_a"]
        assert cmp_ts["groupA"]["survived"] == py_v["surv_a"]
        assert cmp_ts["groupB"]["n"] == py_v["n_b"]
        assert cmp_ts["groupB"]["survived"] == py_v["surv_b"]
        assert math.isclose(cmp_ts["oddsRatio"], py_v["odds_ratio"], rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(cmp_ts["orLow"], py_v["or_95_low"], rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(cmp_ts["orHigh"], py_v["or_95_high"], rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(cmp_ts["fisherP"], py_v["fisher_p"], rel_tol=1e-4, abs_tol=1e-300)

    # Overlapping cohort safeguard triggers cleanly
    assert out["overlapCmp"]["overlapCount"] == 94
    assert out["overlapCmp"]["isValidDisjointComparison"] is False

    # Empty cohort edge case does not crash
    assert out["emptyCmp"]["groupA"]["n"] == 0
    assert out["emptyCmp"]["fisherP"] is None
