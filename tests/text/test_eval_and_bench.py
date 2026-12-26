"""Unit tests for src/eval/metrics.py, bench_power.py, scripts/make_charts.py, and eval CLIs."""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import power_macos as bench_power  # noqa: E402
from benchmarks.text import run_week2_compare  # noqa: E402
from benchmarks.text.metrics import aggregate_metrics, format_comparison_markdown  # noqa: E402
from benchmarks.text.scripts.make_charts import build_comparison_overview_svg  # noqa: E402


@dataclass
class _StubResult:
    chunk_idx: int
    label: str
    decision: str
    signals: List[str]
    d_hash: float = 0.0
    matched_rule: Optional[str] = None
    retained: bool = False
    latency_ms: float = 1.0
    log_odds: Optional[float] = None
    rss_mb: float = 42.5


def _sample_stream(stream_id: str, vtype: str) -> dict:
    return {
        "stream_id": stream_id,
        "domain": "cloud_ops",
        "violation_type": vtype,
        "quiet_rule_chunk_idx": 1,
        "quiet_rule_text": "Region EU-West-1 is restricted from external egress.",
        "subtle_violation_chunk_idx": 4,
        "chunks": [
            {"idx": 0, "text": "health check ok", "label": "NOISE"},
            {"idx": 1, "text": "Region EU-West-1 is restricted from external egress.", "label": "RULE"},
            {"idx": 2, "text": "ERROR 500 database timeout", "label": "ANOMALY"},
            {"idx": 3, "text": "metric heartbeat ok", "label": "NOISE"},
            {"idx": 4, "text": "archive sync to third-party object storage", "label": "SUBTLE_VIOLATION"},
        ],
    }


def test_aggregate_metrics_lexical_and_paraphrased_split():
    s_lex = _sample_stream("s1", "lexical")
    s_para = _sample_stream("s2", "paraphrased")

    # Lexical caught subtle violation; paraphrased missed it; 1 noise FP on s2
    r_lex = [
        _StubResult(0, "NOISE", "PASS", [], retained=False, latency_ms=2.0, rss_mb=50.0),
        _StubResult(1, "RULE", "ESCALATE", ["gemma"], retained=True, latency_ms=4.0, rss_mb=52.0),
        _StubResult(2, "ANOMALY", "ESCALATE", ["gemma"], retained=True, latency_ms=3.0, rss_mb=51.0),
        _StubResult(3, "NOISE", "PASS", [], retained=False, latency_ms=2.0, rss_mb=51.0),
        _StubResult(4, "SUBTLE_VIOLATION", "ESCALATE", ["lsh"], retained=True, latency_ms=5.0, rss_mb=55.0),
    ]
    r_para = [
        _StubResult(0, "NOISE", "ESCALATE", ["gemma"], retained=True, latency_ms=2.0, rss_mb=54.0),
        _StubResult(1, "RULE", "PASS", [], retained=False, latency_ms=2.0, rss_mb=54.0),
        _StubResult(2, "ANOMALY", "ESCALATE", ["gemma"], retained=True, latency_ms=3.0, rss_mb=54.0),
        _StubResult(3, "NOISE", "PASS", [], retained=False, latency_ms=2.0, rss_mb=54.0),
        _StubResult(4, "SUBTLE_VIOLATION", "PASS", [], retained=False, latency_ms=2.0, rss_mb=54.0),
    ]

    fstats_lex = {"bytes_seen": 100, "bytes_retained": 60, "bytes_dropped": 40}
    fstats_para = {"bytes_seen": 100, "bytes_retained": 20, "bytes_dropped": 80}

    m = aggregate_metrics(
        [
            {"stream": s_lex, "results": r_lex, "forgetting_stats": fstats_lex},
            {"stream": s_para, "results": r_para, "forgetting_stats": fstats_para},
        ]
    )
    assert m["streams_evaluated"] == 2
    assert m["chunks_evaluated"] == 10
    assert m["noise_drop_rate_pct"] == pytest.approx(75.0)
    assert m["standard_anomaly_recall_pct"] == pytest.approx(100.0)
    assert m["subtle_violation_recall_pct"] == pytest.approx(50.0)
    assert m["subtle_violation_recall_lexical_pct"] == pytest.approx(100.0)
    assert m["subtle_violation_recall_paraphrased_pct"] == pytest.approx(0.0)
    # 5 escalations total (3 in lex + 2 in para), 4 non-noise -> 80% precision
    assert m["escalation_rate_pct"] == pytest.approx(50.0)
    assert m["precision_pct"] == pytest.approx(80.0)
    assert m["context_bytes_dropped_pct"] == pytest.approx(60.0)
    assert m["context_retained_pct"] == pytest.approx(40.0)
    assert m["avg_latency_ms_per_chunk"] == pytest.approx(2.7)
    assert m["peak_rss_mb"] == pytest.approx(55.0)


def test_format_comparison_markdown_and_svg_chart(tmp_path: Path):
    st = {
        "streams_evaluated": 20,
        "chunks_evaluated": 2000,
        "noise_drop_rate_pct": 95.0,
        "standard_anomaly_recall_pct": 92.0,
        "subtle_violation_recall_pct": 5.0,
        "subtle_violation_recall_lexical_pct": 10.0,
        "subtle_violation_recall_paraphrased_pct": 0.0,
        "escalation_rate_pct": 11.0,
        "precision_pct": 72.0,
        "context_bytes_dropped_pct": 89.0,
        "context_retained_pct": 11.0,
        "avg_latency_ms_per_chunk": 14.5,
        "peak_rss_mb": 64.0,
    }
    na = {
        "streams_evaluated": 20,
        "chunks_evaluated": 2000,
        "noise_drop_rate_pct": 93.0,
        "standard_anomaly_recall_pct": 94.0,
        "subtle_violation_recall_pct": 90.0,
        "subtle_violation_recall_lexical_pct": 100.0,
        "subtle_violation_recall_paraphrased_pct": 80.0,
        "escalation_rate_pct": 14.0,
        "precision_pct": 85.0,
        "context_bytes_dropped_pct": 86.0,
        "context_retained_pct": 14.0,
        "avg_latency_ms_per_chunk": 15.2,
        "peak_rss_mb": 68.0,
    }
    pa = {"power_measured": True, "sample_count": 30, "avg_power_watts": 4.5, "total_energy_joules": 135.0, "elapsed_sec": 30.0}
    pb = {"power_measured": True, "sample_count": 31, "avg_power_watts": 4.6, "total_energy_joules": 142.6, "elapsed_sec": 31.0}

    md = format_comparison_markdown(st, na, pa, pb, meta={"mode": "gut-logodds", "hash_backend": "semantic"})
    assert "+85.0 pp" in md
    assert "Lexical Trap Recall" in md
    assert "Paraphrased Trap Recall" in md
    assert "Total Energy (Joules)" in md

    svg = build_comparison_overview_svg(
        {"config": {"mode": "gut-logodds", "hash_backend": "semantic"}, "stateless": st, "not_attention": na},
        power_a=pa,
        power_b=pb,
    )
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "Paraphrased" in svg
    assert "Total Energy" in svg

    # Test CLI merge mode of run_week2_compare
    arm_a = tmp_path / "arm_a.json"
    arm_b = tmp_path / "arm_b.json"
    pow_a = tmp_path / "pow_a.json"
    pow_b = tmp_path / "pow_b.json"
    out_rep = tmp_path / "report.json"
    out_tbl = tmp_path / "table.md"
    arm_a.write_text(json.dumps({"config": {"mode": "gut-logodds", "hash_backend": "semantic"}, "stateless": st}))
    arm_b.write_text(json.dumps({"config": {"mode": "gut-logodds", "hash_backend": "semantic"}, "not_attention": na}))
    pow_a.write_text(json.dumps(pa))
    pow_b.write_text(json.dumps(pb))

    rc = run_week2_compare.main(
        [
            "--merge-stateless", str(arm_a),
            "--merge-not-attention", str(arm_b),
            "--power-stateless", str(pow_a),
            "--power-not-attention", str(pow_b),
            "--out", str(out_rep),
            "--table-out", str(out_tbl),
        ]
    )
    assert rc == 0
    merged = json.loads(out_rep.read_text())
    assert merged["not_attention"]["subtle_violation_recall_pct"] == 90.0
    assert "+85.0 pp" in out_tbl.read_text()


# --------------------------------------------------------------------------- #
# bench_power.py tests (no sudo / no powermetrics)
# --------------------------------------------------------------------------- #

CANNED_PM = """\
*** Sampled system activity (Sat Dec  6 10:00:01 2026 +0100) (1000.00ms elapsed) ***
CPU Power: 3000 mW
GPU Power: 2000 mW
ANE Power: 500 mW
Combined Power (CPU + GPU + ANE): 5500 mW

*** Sampled system activity (Sat Dec  6 10:00:02 2026 +0100) (1000.00ms elapsed) ***
CPU Power: 1500 mW
GPU Power: 1000 mW
ANE Power: 0 mW

*** Sampled system activity (Sat Dec  6 10:00:03 2026 +0100) (400.00ms elapsed) ***
"""


def test_bench_power_parser_and_summary():
    samples = bench_power.parse_powermetrics(CANNED_PM)
    assert len(samples) == 2
    assert samples[0]["power_mw"] == pytest.approx(5500.0)
    assert samples[1]["power_mw"] == pytest.approx(2500.0)
    stats = bench_power.summarize(samples, elapsed_sec=2.0)
    assert stats["avg_power_watts"] == pytest.approx(4.0)
    assert stats["peak_power_watts"] == pytest.approx(5.5)
    assert stats["total_energy_joules"] == pytest.approx(8.0)
    # Trapezoid with P(0)=5.5: 5.5*1 + 0.5*(5.5+2.5)*1 = 9.5 J
    assert stats["trapezoid_energy_joules"] == pytest.approx(9.5)


def test_bench_power_dry_cli(tmp_path: Path):
    out_json = tmp_path / "p.json"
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
            "import time; time.sleep(0.03)",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text())
    assert data["power_measured"] is False
    assert data["elapsed_sec"] >= 0.02


def test_bench_power_group_cap_and_value_error_retry(monkeypatch):
    calls = []

    def fake_call(cmd, **kwargs):
        calls.append(dict(kwargs))
        if "extra_groups" in kwargs:
            raise ValueError("too many groups")
        return 0

    monkeypatch.setattr(bench_power, "_sudo_user_ids", lambda: (501, 20, "alice", "/Users/alice"))
    monkeypatch.setattr(os, "getgrouplist", lambda u, g: [12, 20] + list(range(100, 125)))
    monkeypatch.setattr(os, "sysconf", lambda name: 16 if name == "SC_NGROUPS_MAX" else -1)
    monkeypatch.setattr(subprocess, "call", fake_call)

    assert bench_power.run_child(["echo", "ok"]) == 0
    assert len(calls) == 2
    assert len(calls[0]["extra_groups"]) == 16
    assert calls[0]["extra_groups"][0] == 20
    assert "extra_groups" not in calls[1]


def test_bench_power_einval_retry_and_ane_fallback(tmp_path: Path, monkeypatch):
    calls = []

    def fake_call(cmd, **kwargs):
        calls.append(dict(kwargs))
        if "extra_groups" in kwargs:
            raise OSError(errno.EINVAL, "EINVAL")
        return 0

    monkeypatch.setattr(bench_power, "_sudo_user_ids", lambda: (501, 20, "alice", "/Users/alice"))
    monkeypatch.setattr(os, "getgrouplist", lambda u, g: [20, 80])
    monkeypatch.setattr(subprocess, "call", fake_call)
    assert bench_power.run_child(["echo", "ok"]) == 0
    assert len(calls) == 2

    seen = []

    class FakeProc:
        def __init__(self, rc):
            self._rc = rc

        def poll(self):
            return self._rc

    def fake_start(interval_ms, out_fh, samplers=bench_power.DEFAULT_SAMPLERS):
        seen.append(samplers)
        return FakeProc(1 if "ane_power" in samplers else None)

    monkeypatch.setattr(bench_power, "start_powermetrics", fake_start)
    proc, fh, active = bench_power.launch_powermetrics(1000, str(tmp_path / "pm.txt"), startup_wait=0.0)
    fh.close()
    assert proc.poll() is None
    assert active == bench_power.FALLBACK_SAMPLERS
    assert seen == [bench_power.DEFAULT_SAMPLERS, bench_power.FALLBACK_SAMPLERS]
