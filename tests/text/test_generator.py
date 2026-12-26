"""Unit tests for data/generate_trap.py and generated contradiction_trap.jsonl."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.text.data.generate_trap import DOMAINS, generate_dataset

from nonattention.memory.lsh_constraints import _STOPWORDS, _TOKEN_RE

VALID_LABELS = {"NOISE", "RULE", "ANOMALY", "SUBTLE_VIOLATION"}
POLICY_CUES = (
    "policy", "restricted", "prohibited", "must not",
    "limit", "forbid", "compliance", "sla",
)


def test_generate_dataset_determinism() -> None:
    a = generate_dataset(num_streams=16, chunks_per_stream=100, seed=42)
    b = generate_dataset(num_streams=16, chunks_per_stream=100, seed=42)
    c = generate_dataset(num_streams=16, chunks_per_stream=100, seed=99)
    assert a == b
    assert a != c


def test_stream_structure_ratios_and_balance() -> None:
    streams = generate_dataset(num_streams=200, chunks_per_stream=100, seed=42)
    assert len(streams) == 200

    domain_counts = Counter(s["domain"] for s in streams)
    vtype_counts = Counter(s["violation_type"] for s in streams)
    assert set(domain_counts.keys()) == set(DOMAINS)
    assert all(cnt == 50 for cnt in domain_counts.values())
    assert vtype_counts == {"lexical": 100, "paraphrased": 100}

    for s in streams:
        chunks = s["chunks"]
        assert len(chunks) == 100
        assert [c["idx"] for c in chunks] == list(range(100))

        labels = Counter(c["label"] for c in chunks)
        assert set(labels.keys()) == VALID_LABELS
        assert labels["RULE"] == 1
        assert labels["SUBTLE_VIOLATION"] == 1
        assert 5 <= labels["ANOMALY"] <= 10
        assert 85 <= labels["NOISE"] <= 90

        r_idx = s["quiet_rule_chunk_idx"]
        v_idx = s["subtle_violation_chunk_idx"]
        assert 1 <= r_idx <= 5
        assert 80 <= v_idx <= 95
        assert chunks[r_idx]["label"] == "RULE"
        assert chunks[r_idx]["text"] == s["quiet_rule_text"]
        assert chunks[v_idx]["label"] == "SUBTLE_VIOLATION"

        # Rule should contain at least one policy cue; noise should not.
        rule_low = s["quiet_rule_text"].lower()
        assert any(cue in rule_low for cue in POLICY_CUES), f"Rule missing cue: {rule_low}"
        for c in chunks:
            if c["label"] == "NOISE":
                low = c["text"].lower()
                assert not any(cue in low for cue in POLICY_CUES), f"Noise has cue: {low}"


def test_paraphrased_violations_have_zero_shared_content_words() -> None:
    streams = generate_dataset(num_streams=200, chunks_per_stream=100, seed=42)
    for s in streams:
        if s["violation_type"] != "paraphrased":
            continue
        rule_tokens = set(_TOKEN_RE.findall(s["quiet_rule_text"].lower())) - _STOPWORDS
        viol_text = s["chunks"][s["subtle_violation_chunk_idx"]]["text"]
        viol_tokens = set(_TOKEN_RE.findall(viol_text.lower())) - _STOPWORDS
        overlap = rule_tokens & viol_tokens
        assert not overlap, (
            f"{s['stream_id']} paraphrased violation shares content tokens {overlap}: "
            f"rule={s['quiet_rule_text']!r} viol={viol_text!r}"
        )


def test_cli_generates_valid_jsonl(tmp_path: Path) -> None:
    out_file = tmp_path / "trap.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "text" / "data" / "generate_trap.py"),
            "--out",
            str(out_file),
            "--num-streams",
            "12",
            "--chunks",
            "100",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote 12 streams" in proc.stdout
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12
    first = json.loads(lines[0])
    for key in (
        "stream_id",
        "domain",
        "violation_type",
        "quiet_rule_chunk_idx",
        "quiet_rule_text",
        "subtle_violation_chunk_idx",
        "chunks",
    ):
        assert key in first


def test_generated_dataset_file_exists_and_matches_default_config(tmp_path: Path) -> None:
    cfg = json.loads((REPO_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    ds_path = tmp_path / "contradiction_trap.jsonl"
    streams = generate_dataset(
        num_streams=cfg["num_streams"],
        chunks_per_stream=cfg["chunks_per_stream"],
        seed=cfg["seed"],
    )
    ds_path.write_text("\n".join(json.dumps(s) for s in streams) + "\n", encoding="utf-8")
    lines = ds_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == cfg["num_streams"]
    sample = json.loads(lines[0])
    assert len(sample["chunks"]) == cfg["chunks_per_stream"]
