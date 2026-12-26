"""Tests for Experiment 05 un-leaked evaluation, Bash 3.2 script, and SVG chart."""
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

from benchmarks.text import run_exp05_unleaked  # noqa: E402
from benchmarks.text.scripts.make_exp05_chart import build_exp05_overview_svg  # noqa: E402


def test_exp05_chart_builder_module_exists():
    assert callable(build_exp05_overview_svg)


@pytest.fixture
def unseen_dataset(tmp_path: Path) -> Path:
    out = tmp_path / "unseen_trap.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "text" / "data" / "generate_unseen_trap.py"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    return out


def test_calibration_only_isolates_split(tmp_path: Path, unseen_dataset: Path):
    ds = unseen_dataset
    cal_out = tmp_path / "calibration.json"
    rc = run_exp05_unleaked.main(
        [
            "--dataset", str(ds),
            "--mock",
            "--calibrate-only",
            "--out", str(cal_out),
        ]
    )
    assert rc == 0
    cal = json.loads(cal_out.read_text())
    assert "tau_novelty" in cal and "tau_embed" in cal
    assert cal["calibration_streams"] == 5
    # Verify ZERO test stream IDs appear in calibration_stream_ids
    all_streams = [json.loads(line) for line in ds.read_text().splitlines() if line.strip()]
    test_ids = {s["stream_id"] for s in all_streams if s.get("split") == "test"}
    assert set(cal["calibration_stream_ids"]).isdisjoint(test_ids)


def test_exp05_mock_arms_merge_and_svg(tmp_path: Path, unseen_dataset: Path):
    ds = unseen_dataset

    cal_p = tmp_path / "cal.json"
    arm_a = tmp_path / "arm_a.json"
    arm_b = tmp_path / "arm_b.json"
    pow_a = tmp_path / "pow_a.json"
    pow_b = tmp_path / "pow_b.json"
    rep_p = tmp_path / "report.json"
    tbl_p = tmp_path / "table.md"

    assert run_exp05_unleaked.main(["--dataset", str(ds), "--mock", "--calibrate-only", "--out", str(cal_p)]) == 0
    assert run_exp05_unleaked.main([
        "--dataset", str(ds), "--mock", "--only", "stateless",
        "--limit-test-streams", "3", "--out", str(arm_a), "--quiet",
    ]) == 0
    assert run_exp05_unleaked.main([
        "--dataset", str(ds), "--mock", "--only", "stage0",
        "--calibration-json", str(cal_p),
        "--limit-test-streams", "3", "--out", str(arm_b), "--quiet",
    ]) == 0

    pow_a.write_text(json.dumps({"power_measured": True, "sample_count": 10, "avg_power_watts": 4.2, "total_energy_joules": 420.0, "elapsed_sec": 100.0}))
    pow_b.write_text(json.dumps({"power_measured": True, "sample_count": 4, "avg_power_watts": 2.1, "total_energy_joules": 84.0, "elapsed_sec": 40.0}))

    assert run_exp05_unleaked.main([
        "--merge-stateless", str(arm_a),
        "--merge-stage0", str(arm_b),
        "--power-stateless", str(pow_a),
        "--power-stage0", str(pow_b),
        "--calibration-json", str(cal_p),
        "--out", str(rep_p),
        "--table-out", str(tbl_p),
    ]) == 0

    rep = json.loads(rep_p.read_text())
    assert rep["stateless"]["streams_evaluated"] == 3
    assert rep["stage0"]["streams_evaluated"] == 3
    assert rep["stage0"]["stage0_skips"] > 0
    assert rep["stage0"]["llm_calls"] < rep["stateless"]["llm_calls"]

    md = tbl_p.read_text()
    assert "Stage-0 Skips" in md
    assert "Unseen Paraphrase Recall" in md
    assert "Total Energy (Joules)" in md

    svg = build_exp05_overview_svg(rep, power_a=json.loads(pow_a.read_text()), power_b=json.loads(pow_b.read_text()))
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "LLM Calls Skipped" in svg
    assert "Total Energy (J)" in svg


def test_exp05_predict_violations_end_to_end_mock(tmp_path: Path, unseen_dataset: Path):
    cal_p = tmp_path / "cal_pv.json"
    arm_a = tmp_path / "arm_a_pv.json"
    arm_b = tmp_path / "arm_b_pv.json"
    rep_p = tmp_path / "report_pv.json"
    tbl_p = tmp_path / "table_pv.md"

    assert run_exp05_unleaked.main([
        "--dataset", str(unseen_dataset), "--mock",
        "--predict-violations", "--violation-examples", "3",
        "--calibrate-only", "--out", str(cal_p),
    ]) == 0
    cal = json.loads(cal_p.read_text())
    assert cal["predict_violations"] is True
    assert cal["violation_examples_per_rule"] == 3

    assert run_exp05_unleaked.main([
        "--dataset", str(unseen_dataset), "--mock",
        "--only", "stateless", "--limit-test-streams", "3",
        "--out", str(arm_a), "--quiet",
    ]) == 0
    assert run_exp05_unleaked.main([
        "--dataset", str(unseen_dataset), "--mock",
        "--only", "stage0", "--calibration-json", str(cal_p),
        "--predict-violations", "--violation-examples", "3",
        "--limit-test-streams", "3", "--out", str(arm_b), "--quiet",
    ]) == 0
    assert run_exp05_unleaked.main([
        "--merge-stateless", str(arm_a),
        "--merge-stage0", str(arm_b),
        "--calibration-json", str(cal_p),
        "--out", str(rep_p),
        "--table-out", str(tbl_p),
    ]) == 0

    rep = json.loads(rep_p.read_text())
    assert rep["config"]["predict_violations"] is True
    assert rep["stage0"]["stage0_skips"] > 0
    assert "+TRIZ#10 pred-viol" in tbl_p.read_text()

    svg = build_exp05_overview_svg(rep)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "+TRIZ#10 pred-viol" in svg
