"""Unit tests for bench_power.py and scripts/make_pr_table.py (no sudo / powermetrics)."""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import power_macos as bench_power  # noqa: E402
from benchmarks.vision.make_pr_table import build_table  # noqa: E402

CANNED_COMBINED = """\
Machine model: MacBookPro17,1
OS version: 24D60
Boot args:

*** Sampled system activity (Fri Dec  4 19:00:01 2026 +0100) (1000.00ms elapsed) ***

**** Processor usage ****
CPU Power: 4200 mW
GPU Power: 3100 mW
ANE Power: 700 mW
Combined Power (CPU + GPU + ANE): 8000 mW

*** Sampled system activity (Fri Dec  4 19:00:02 2026 +0100) (1005.00ms elapsed) ***

**** Processor usage ****
CPU Power: 6000 mW
GPU Power: 5500 mW
ANE Power: 500 mW
Combined Power (CPU + GPU + ANE): 12000 mW

*** Sampled system activity (Fri Dec  4 19:00:03 2026 +0100) (995.00ms elapsed) ***

**** Processor usage ****
CPU Power: 1500 mW
GPU Power: 500 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 2000 mW
"""

CANNED_COMPONENT_FALLBACK = """\
*** Sampled system activity (Fri Dec  4 19:00:01 2026 +0100) (1000ms elapsed) ***
CPU Power: 1250.5 mW
GPU Power: 749.5 mW
ANE Power: 0 mW

*** Sampled system activity (Fri Dec  4 19:00:02 2026 +0100) (1000ms elapsed) ***
CPU Power: 2000 mW
GPU Power: 1000 mW
ANE Power: 500 mW

*** Sampled system activity (Fri Dec  4 19:00:03 2026 +0100) (512ms elapsed) ***
**** Processor usage ****
"""


def test_parse_combined_power_samples():
    samples = bench_power.parse_powermetrics(CANNED_COMBINED)
    assert len(samples) == 3
    assert [s["power_mw"] for s in samples] == [8000.0, 12000.0, 2000.0]
    assert [s["interval_ms"] for s in samples] == [1000.0, 1005.0, 995.0]


def test_parse_fallback_and_truncated_tail():
    samples = bench_power.parse_powermetrics(CANNED_COMPONENT_FALLBACK)
    # Trailing sample had no power lines (e.g. killed on SIGINT) and must be skipped.
    assert len(samples) == 2
    assert samples[0]["power_mw"] == pytest.approx(2000.0)
    assert samples[1]["power_mw"] == pytest.approx(3500.0)


def test_parse_headerless_and_empty():
    raw = "Combined Power (CPU + GPU + ANE): 4500 mW\nCombined Power (CPU + GPU + ANE): 5500.5 mW\n"
    samples = bench_power.parse_powermetrics(raw)
    assert [s["power_mw"] for s in samples] == [4500.0, 5500.5]
    assert all(s["interval_ms"] is None for s in samples)
    assert bench_power.parse_powermetrics("") == []


def test_summarize_and_trapezoid():
    samples = [
        {"power_mw": 10000.0, "interval_ms": 1000.0},  # 10 W over 1s
        {"power_mw": 20000.0, "interval_ms": 1000.0},  # 20 W over 1s
        {"power_mw": 0.0, "interval_ms": 1000.0},      # 0 W over 1s
    ]
    stats = bench_power.summarize(samples, elapsed_sec=3.0)
    assert stats["sample_count"] == 3
    assert stats["avg_power_watts"] == pytest.approx(10.0)
    assert stats["peak_power_watts"] == pytest.approx(20.0)
    assert stats["min_power_watts"] == pytest.approx(0.0)
    assert stats["total_energy_joules"] == pytest.approx(30.0)
    assert stats["sampled_energy_joules"] == pytest.approx(30.0)
    # Trapezoid with P(0)=10W: 0.5*(10+10)*1 + 0.5*(10+20)*1 + 0.5*(20+0)*1 = 10 + 15 + 10 = 35 J
    assert stats["trapezoid_energy_joules"] == pytest.approx(35.0)


def test_summarize_empty_samples():
    stats = bench_power.summarize([], elapsed_sec=1.5)
    assert stats["sample_count"] == 0
    assert stats["avg_power_watts"] == 0.0
    assert stats["peak_power_watts"] == 0.0
    assert stats["total_energy_joules"] == 0.0
    assert stats["trapezoid_energy_joules"] == 0.0


def test_cli_dry_mode(tmp_path: Path):
    out_json = tmp_path / "power_dry.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "power_macos.py"),
            "--no-power",
            "--label",
            "dry_test",
            "--out",
            str(out_json),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(0.05)",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text())
    assert data["label"] == "dry_test"
    assert data["exit_code"] == 0
    assert data["power_measured"] is False
    assert data["sample_count"] == 0
    assert data["elapsed_sec"] >= 0.04


def test_cli_propagates_child_exit_code(tmp_path: Path):
    out_json = tmp_path / "power_fail.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "power_macos.py"),
            "--no-power",
            "--out",
            str(out_json),
            "--",
            sys.executable,
            "-c",
            "import sys; sys.exit(7)",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 7
    data = json.loads(out_json.read_text())
    assert data["exit_code"] == 7


def test_make_pr_table_merges_run_and_power():
    run_a = {
        "config": {"fps": 1.0, "mock_vision": False},
        "total_frames": 120,
        "vision_calls": 120,
        "frames_skipped": 0,
        "events_detected": 25,
        "avg_gate_ms": 0.0,
        "elapsed_sec": 120.5,
        "recall": {"events_total": 2, "events_caught": 2, "event_recall": 1.0, "frame_recall": 1.0},
    }
    run_b = {
        "config": {"fps": 1.0, "mock_vision": False},
        "total_frames": 120,
        "vision_calls": 19,
        "frames_skipped": 101,
        "events_detected": 16,
        "avg_gate_ms": 0.42,
        "elapsed_sec": 120.1,
        "recall": {"events_total": 2, "events_caught": 2, "event_recall": 1.0, "frame_recall": 0.64},
    }
    power_a = {
        "power_measured": True,
        "sample_count": 120,
        "avg_power_watts": 10.0,
        "peak_power_watts": 18.0,
        "total_energy_joules": 1205.0,
        "trapezoid_energy_joules": 1198.0,
        "elapsed_sec": 120.5,
    }
    power_b = {
        "power_measured": True,
        "sample_count": 120,
        "avg_power_watts": 2.5,
        "peak_power_watts": 14.0,
        "total_energy_joules": 300.25,
        "trapezoid_energy_joules": 299.0,
        "elapsed_sec": 120.1,
    }
    md = build_table(run_a, run_b, power_a, power_b)
    assert "| **Gemma 4 Vision Calls** | 120 | 19 | -84.2% |" in md
    assert "| **Avg SoC Power (Watts)** | 10.00 W | 2.50 W | -75.0% |" in md
    assert "| **Total Energy (Joules)** | 1205.0 J | 300.2 J | -75.1% |" in md
    assert "2/2 (100%)" in md
    assert "0.0 pp (no loss)" in md


def test_run_child_caps_extra_groups_to_ngroups_max(monkeypatch):
    calls = []

    def fake_call(cmd, **kwargs):
        calls.append(dict(kwargs))
        return 0

    monkeypatch.setattr(bench_power, "_sudo_user_ids", lambda: (501, 20, "alice", "/Users/alice"))
    # 25 groups with duplicates and primary gid=20 not at index 0
    monkeypatch.setattr(os, "getgrouplist", lambda user, gid: [12, 61, 20, 12] + list(range(100, 125)))
    monkeypatch.setattr(os, "sysconf", lambda name: 16 if name == "SC_NGROUPS_MAX" else -1)
    monkeypatch.setattr(subprocess, "call", fake_call)

    rc = bench_power.run_child(["echo", "hi"])
    assert rc == 0
    assert len(calls) == 1
    eg = calls[0]["extra_groups"]
    assert len(eg) == 16
    assert eg[0] == 20
    assert len(set(eg)) == 16


def test_run_child_retries_on_value_error_too_many_groups(monkeypatch):
    calls = []

    def fake_call(cmd, **kwargs):
        calls.append(dict(kwargs))
        if "extra_groups" in kwargs:
            raise ValueError("too many groups")
        return 0

    monkeypatch.setattr(bench_power, "_sudo_user_ids", lambda: (501, 20, "alice", "/Users/alice"))
    monkeypatch.setattr(os, "getgrouplist", lambda user, gid: list(range(25)))
    monkeypatch.setattr(subprocess, "call", fake_call)

    rc = bench_power.run_child(["echo", "hi"])
    assert rc == 0
    assert len(calls) == 2
    assert "extra_groups" in calls[0]
    assert "extra_groups" not in calls[1]
    assert calls[1]["user"] == 501
    assert calls[1]["group"] == 20


def test_run_child_retries_on_macos_ngroups_einval(monkeypatch):
    calls = []

    def fake_call(cmd, **kwargs):
        calls.append(dict(kwargs))
        if "extra_groups" in kwargs:
            raise OSError(errno.EINVAL, "Invalid argument (NGROUPS_MAX)")
        return 0

    monkeypatch.setattr(bench_power, "_sudo_user_ids", lambda: (501, 20, "alice", "/Users/alice"))
    monkeypatch.setattr(os, "getgrouplist", lambda user, gid: list(range(20)))
    monkeypatch.setattr(subprocess, "call", fake_call)

    rc = bench_power.run_child(["echo", "hi"])
    assert rc == 0
    assert len(calls) == 2
    assert "extra_groups" in calls[0]
    assert "extra_groups" not in calls[1]
    assert calls[1]["user"] == 501
    assert calls[1]["group"] == 20


def test_launch_powermetrics_falls_back_when_ane_sampler_rejected(tmp_path: Path, monkeypatch):
    seen_samplers = []

    class FakeProc:
        def __init__(self, exit_code):
            self._rc = exit_code

        def poll(self):
            return self._rc

    def fake_start(interval_ms, out_fh, samplers=bench_power.DEFAULT_SAMPLERS):
        seen_samplers.append(samplers)
        if "ane_power" in samplers:
            out_fh.write("unrecognized sampler: ane_power\n")
            out_fh.flush()
            return FakeProc(1)
        return FakeProc(None)

    monkeypatch.setattr(bench_power, "start_powermetrics", fake_start)
    raw_path = str(tmp_path / "pm.txt")
    proc, fh, active = bench_power.launch_powermetrics(1000, raw_path, startup_wait=0.0)
    try:
        assert proc.poll() is None
        assert active == bench_power.FALLBACK_SAMPLERS
        assert seen_samplers == [bench_power.DEFAULT_SAMPLERS, bench_power.FALLBACK_SAMPLERS]
    finally:
        fh.close()


def test_launch_powermetrics_fails_fast_when_both_fail(tmp_path: Path, monkeypatch):
    class DeadProc:
        def poll(self):
            return 1

    def fake_start(interval_ms, out_fh, samplers=bench_power.DEFAULT_SAMPLERS):
        out_fh.write(f"error for {samplers}\n")
        out_fh.flush()
        return DeadProc()

    monkeypatch.setattr(bench_power, "start_powermetrics", fake_start)
    with pytest.raises(RuntimeError, match="powermetrics failed to start"):
        bench_power.launch_powermetrics(1000, str(tmp_path / "pm.txt"), startup_wait=0.0)


def test_makedirs_for_user_chowns_new_dirs(tmp_path: Path, monkeypatch):
    chowned = []
    monkeypatch.setattr(bench_power, "_chown_to_sudo_user", lambda p: chowned.append(p))
    target = tmp_path / "a" / "b"
    bench_power._makedirs_for_user(str(target))
    assert target.is_dir()
    assert chowned == [str(tmp_path / "a"), str(target)]


def test_make_pr_table_zero_samples_and_empty_gt_slice():
    run_a = {
        "config": {"fps": 0.0, "mock_vision": False},
        "total_frames": 10,
        "vision_calls": 10,
        "frames_skipped": 0,
        "events_detected": 0,
        "recall": {"events_total": 0, "events_caught": 0, "event_recall": None, "frame_recall": None},
    }
    run_b = dict(run_a, vision_calls=1, frames_skipped=9)
    power_a = {"power_measured": True, "sample_count": 0, "elapsed_sec": 1.0}
    power_b = {"power_measured": True, "sample_count": 0, "elapsed_sec": 0.5}
    md = build_table(run_a, run_b, power_a, power_b)
    assert "0/0 GT events in slice (0 alerts)" in md
    assert "captured 0 power samples" in md
    assert "Power telemetry was skipped" not in md
