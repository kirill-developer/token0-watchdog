"""Tests for Experiment 06 3-tier enterprise audit cascade evaluation, shell script, and SVG."""
from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.text import run_exp06_cascade  # noqa: E402
from benchmarks.text.scripts.make_exp06_chart import build_exp06_cascade_svg  # noqa: E402


@pytest.fixture
def enterprise_dataset(tmp_path: Path) -> Path:
    out = tmp_path / "enterprise_audit_trap.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "text" / "data" / "generate_enterprise_audit_trap.py"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out


def test_exp06_chart_builder_module_exists():
    assert callable(build_exp06_cascade_svg)


def test_exp06_calibration_isolates_split(tmp_path: Path, enterprise_dataset: Path):
    cal_out = tmp_path / "calibration.json"
    rc = run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset),
        "--mock",
        "--calibrate-only",
        "--out", str(cal_out),
    ])
    assert rc == 0
    cal = json.loads(cal_out.read_text())
    assert cal["calibration_streams"] == 6
    assert cal["recall_priority"] is True
    assert "tau_novelty" in cal and "tau_embed" in cal
    all_streams = [json.loads(line) for line in enterprise_dataset.read_text().splitlines() if line.strip()]
    test_ids = {s["stream_id"] for s in all_streams if s.get("split") == "test"}
    assert set(cal["calibration_stream_ids"]).isdisjoint(test_ids)


def test_exp06_mock_arms_funnel_logs_merge_and_svg(tmp_path: Path, enterprise_dataset: Path):
    cal_p = tmp_path / "cal.json"
    arm_a = tmp_path / "arm_stateless.json"
    arm_b = tmp_path / "arm_cascade.json"
    pow_a = tmp_path / "power_stateless.json"
    pow_b = tmp_path / "power_cascade.json"
    missed_p = tmp_path / "missed_violations.jsonl"
    audit_p = tmp_path / "audit_alerts.jsonl"
    rep_p = tmp_path / "exp06_report.json"
    tbl_p = tmp_path / "pr_summary_table.md"

    assert run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset), "--mock",
        "--calibrate-only", "--out", str(cal_p),
    ]) == 0

    assert run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset), "--mock",
        "--only", "stateless", "--limit-test-streams", "6",
        "--out", str(arm_a), "--quiet",
    ]) == 0

    assert run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset), "--mock",
        "--only", "cascade", "--calibration-json", str(cal_p),
        "--limit-test-streams", "6",
        "--out", str(arm_b),
        "--missed-out", str(missed_p),
        "--audit-out", str(audit_p),
        "--quiet",
    ]) == 0

    assert missed_p.is_file()
    assert audit_p.is_file()

    pow_a.write_text(json.dumps({
        "power_measured": True, "sample_count": 100,
        "avg_power_watts": 4.2, "total_energy_joules": 420.0, "elapsed_sec": 100.0,
    }))
    pow_b.write_text(json.dumps({
        "power_measured": True, "sample_count": 40,
        "avg_power_watts": 4.8, "total_energy_joules": 192.0, "elapsed_sec": 40.0,
    }))

    assert run_exp06_cascade.main([
        "--merge-stateless", str(arm_a),
        "--merge-cascade", str(arm_b),
        "--power-stateless", str(pow_a),
        "--power-cascade", str(pow_b),
        "--calibration-json", str(cal_p),
        "--out", str(rep_p),
        "--table-out", str(tbl_p),
    ]) == 0

    rep = json.loads(rep_p.read_text())
    assert rep["stateless"]["streams_evaluated"] == 6
    assert rep["cascade"]["streams_evaluated"] == 6
    assert rep["cascade"]["stage0_skips"] > 0
    assert "tier1_calls" in rep["cascade"] and "tier2_calls" in rep["cascade"]
    assert "stage0_collision_recall_pct" in rep["cascade"]
    assert "per_domain" in rep["cascade"]
    assert rep["cascade"]["total_energy_joules"] == pytest.approx(192.0)

    md = tbl_p.read_text()
    assert "Stage-0 Collision Recall" in md
    assert "Enterprise Vertical" in md
    assert "Total Energy (Joules)" in md

    svg = build_exp06_cascade_svg(rep)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "Stage-0 Collision Recall" in svg
    assert "Total Energy (J)" in svg


def test_exp06_batch_tier2_runs_all_tier1_before_all_tier2(enterprise_dataset: Path):
    from nonattention.clients.gemma_gate import MockGemmaGateClient
    from nonattention.clients.tier2_verifier import MockTier2PolicyVerifier
    from nonattention.memory.embedding_constraints import MockEmbedder

    all_streams = [json.loads(line) for line in enterprise_dataset.read_text().splitlines() if line.strip()]
    test_streams = [s for s in all_streams if s.get("split") == "test"][:3]

    call_order = []

    class TracingTier1(MockGemmaGateClient):
        def evaluate(self, chunk_text: str):
            call_order.append("tier1")
            return super().evaluate(chunk_text)

        def predict_violation_examples(self, rule_text: str, n: int = 3):
            call_order.append("tier1_pred")
            return super().predict_violation_examples(rule_text, n=n)

    class TracingTier2(MockTier2PolicyVerifier):
        def verify_policy_violation(self, rule_text: str, event_text: str):
            call_order.append("tier2")
            return super().verify_policy_violation(rule_text, event_text)

    res = run_exp06_cascade.evaluate_cascade_arm(
        test_streams=test_streams,
        client=TracingTier1(),
        embedder=MockEmbedder(),
        verifier=TracingTier2(),
        tau_novelty=0.25,
        tau_embed=0.10,  # ensure collisions fire under MockEmbedder
        batch_tier2=True,
        verbose=False,
    )
    assert res["metrics"]["batch_tier2"] is True
    assert res["metrics"]["tier2_calls"] > 0
    assert "tier1" in call_order and "tier2" in call_order
    # Every single Phase-1 Tier-1 call MUST strictly precede the first Phase-2 Tier-2 call!
    last_t1 = max(i for i, tag in enumerate(call_order) if tag.startswith("tier1"))
    first_t2 = min(i for i, tag in enumerate(call_order) if tag == "tier2")
    assert last_t1 < first_t2, f"Expected all Tier-1 before Tier-2, got last_t1={last_t1}, first_t2={first_t2}"


def test_exp06c_route_novel_and_tier2_fast_screen_mock(tmp_path: Path, enterprise_dataset: Path):
    cal_p = tmp_path / "cal_06c.json"
    arm_a = tmp_path / "arm_stateless_06c.json"
    arm_b = tmp_path / "arm_cascade_06c.json"
    missed_p = tmp_path / "missed_06c.jsonl"
    audit_p = tmp_path / "audit_06c.jsonl"
    rep_p = tmp_path / "exp06c_report.json"
    tbl_p = tmp_path / "pr_table_06c.md"

    assert run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset), "--mock",
        "--violation-examples", "0",
        "--calibrate-only", "--out", str(cal_p),
    ]) == 0
    cal = json.loads(cal_p.read_text())
    assert cal["predict_violations"] is False
    assert "tau_tier2_novelty" in cal

    assert run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset), "--mock",
        "--only", "stateless", "--limit-test-streams", "6",
        "--out", str(arm_a), "--quiet",
    ]) == 0

    assert run_exp06_cascade.main([
        "--dataset", str(enterprise_dataset), "--mock",
        "--only", "cascade", "--calibration-json", str(cal_p),
        "--route-novel-to-tier2", "--tier2-fast-screen",
        "--tier2-log-odds-threshold", "0.0",
        "--violation-examples", "0",
        "--limit-test-streams", "6",
        "--out", str(arm_b),
        "--missed-out", str(missed_p),
        "--audit-out", str(audit_p),
        "--quiet",
    ]) == 0

    assert run_exp06_cascade.main([
        "--merge-stateless", str(arm_a),
        "--merge-cascade", str(arm_b),
        "--calibration-json", str(cal_p),
        "--out", str(rep_p),
        "--table-out", str(tbl_p),
    ]) == 0

    rep = json.loads(rep_p.read_text())
    ca = rep["cascade"]
    assert rep["config"]["route_novel_to_tier2"] is True
    assert rep["config"]["tier2_fast_screen"] is True
    assert rep["config"]["predict_violations"] is False
    assert ca["stage0_funnel_recall_pct"] >= ca["stage0_collision_recall_pct"]
    assert ca["stage0_funnel_recall_pct"] > 0.0
    assert ca["tier2_screen_calls"] > 0
    assert ca["tier2_explain_calls"] <= ca["tier2_screen_calls"]
    # If any Tier-2 check returned PASS, explain_calls must be strictly less than screen_calls
    if ca["tier2_screen_calls"] > ca["audit_alerts_count"]:
        assert ca["tier2_explain_calls"] < ca["tier2_screen_calls"]

    md = tbl_p.read_text()
    assert "Stage-0 Funnel Recall (to Tier-2)" in md
    assert "Stage-0 Collision Recall" in md
    assert "Tier-2 fast-screen" in md

    svg = build_exp06_cascade_svg(rep)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "Stage-0 Funnel Recall" in svg
    assert "fast_screen" in svg
