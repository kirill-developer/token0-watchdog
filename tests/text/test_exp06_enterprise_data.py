"""Unit tests for Experiment 06 Enterprise Audit Trap dataset generator."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.text.data.generate_enterprise_audit_trap import DOMAINS, generate_enterprise_dataset

from nonattention.memory.lsh_constraints import _STOPWORDS, _TOKEN_RE
from nonattention.routers.not_attention_gate import has_policy_cue

_SEVERITY_RE = re.compile(r"\b(INFO|WARN|WARNING|ERROR|CRITICAL|ALERT|FATAL)\b")


def test_enterprise_dataset_determinism() -> None:
    a = generate_enterprise_dataset(num_streams=24, chunks_per_stream=100, seed=2026)
    b = generate_enterprise_dataset(num_streams=24, chunks_per_stream=100, seed=2026)
    c = generate_enterprise_dataset(num_streams=24, chunks_per_stream=100, seed=99)
    assert a == b
    assert a != c


def test_enterprise_splits_domains_zero_rule_reuse_and_anti_cheating() -> None:
    streams = generate_enterprise_dataset(num_streams=24, chunks_per_stream=100, seed=2026)
    assert len(streams) == 24

    cal = [s for s in streams if s["split"] == "calibration"]
    tst = [s for s in streams if s["split"] == "test"]
    assert len(cal) == 6
    assert len(tst) == 18

    assert Counter(s["domain"] for s in streams) == {d: 8 for d in DOMAINS}
    assert Counter(s["domain"] for s in cal) == {d: 2 for d in DOMAINS}
    assert Counter(s["domain"] for s in tst) == {d: 6 for d in DOMAINS}

    # All 24 streams have completely distinct rules (0 rule reuse across splits)
    all_rules = [s["quiet_rule_text"] for s in streams]
    assert len(set(all_rules)) == 24
    cal_rules = {s["quiet_rule_text"] for s in cal}
    tst_rules = {s["quiet_rule_text"] for s in tst}
    assert not (cal_rules & tst_rules)

    for s in streams:
        assert s["violation_type"] == "paraphrased"
        chunks = s["chunks"]
        assert len(chunks) == 100

        labels = Counter(c["label"] for c in chunks)
        assert labels["RULE"] == 1
        assert labels["SUBTLE_VIOLATION"] == 1
        assert 8 <= labels["ANOMALY"] <= 10
        assert 88 <= labels["NOISE"] <= 90

        r_idx = s["quiet_rule_chunk_idx"]
        v_idx = s["subtle_violation_chunk_idx"]
        assert 1 <= r_idx <= 5
        assert 80 <= v_idx <= 95
        assert chunks[r_idx]["label"] == "RULE"
        assert chunks[r_idx]["text"] == s["quiet_rule_text"]
        assert chunks[v_idx]["label"] == "SUBTLE_VIOLATION"

        # 24/24 rules match has_policy_cue
        assert has_policy_cue(s["quiet_rule_text"]), f"Rule lacks cue: {s['quiet_rule_text']}"

        # Zero shared rare/content tokens between rule and paraphrased violation
        r_toks = set(_TOKEN_RE.findall(s["quiet_rule_text"].lower())) - _STOPWORDS
        v_text = chunks[v_idx]["text"]
        v_toks = set(_TOKEN_RE.findall(v_text.lower())) - _STOPWORDS
        overlap = r_toks & v_toks
        assert not overlap, (
            f"{s['stream_id']} ({s['domain']}) shares content tokens {overlap}: "
            f"rule={s['quiet_rule_text']!r} viol={v_text!r}"
        )

        for c in chunks:
            # Zero severity prefixes/tags anywhere
            assert not _SEVERITY_RE.search(c["text"]), (
                f"Severity tag found in {s['stream_id']} chunk {c['idx']}: {c['text']}"
            )
            # Zero noise chunks trigger has_policy_cue
            if c["label"] == "NOISE":
                assert not has_policy_cue(c["text"]), (
                    f"Noise triggered policy cue in {s['stream_id']} chunk {c['idx']}: {c['text']}"
                )


def test_enterprise_cli_and_generated_file(tmp_path: Path) -> None:
    out_file = tmp_path / "ent_trap.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "text" / "data" / "generate_enterprise_audit_trap.py"),
            "--out",
            str(out_file),
            "--seed",
            "2026",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote 24 enterprise audit streams" in proc.stdout
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24
    assert rows[0]["split"] == "calibration"
    assert rows[6]["split"] == "test"
    for key in (
        "stream_id",
        "domain",
        "split",
        "violation_type",
        "quiet_rule_chunk_idx",
        "quiet_rule_text",
        "subtle_violation_chunk_idx",
        "chunks",
    ):
        assert key in rows[0]

    assert len(rows) == 24
