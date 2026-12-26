"""Tests for Exp 07 held-out multi-policy dataset, fair baselines, and runner."""
from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from benchmarks.text import exp07_dataset, run_exp07_benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_run_exp07_shell_syntax():
    proc = subprocess.run(
        ["/bin/bash", "-n", str(REPO_ROOT / "benchmarks" / "text" / "run_exp07.sh")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_exp07_dataset_determinism_disjointness_and_balance(tmp_path: Path):
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    m1 = exp07_dataset.write_exp07_dataset(d1, seed=2027)
    m2 = exp07_dataset.write_exp07_dataset(d2, seed=2027)

    assert m1["cal_sha256"] == m2["cal_sha256"]
    assert m1["test_sha256"] == m2["test_sha256"]
    assert m1["cal_count"] == 400
    assert m1["test_count"] == 1500
    assert m1["cal_positives"] == 30
    assert m1["cal_hard_negatives"] == 30
    assert m1["test_positives"] == 100
    assert m1["test_hard_negatives"] == 100
    assert m1["test_lexical_positives"] == 37
    assert m1["test_paraphrased_positives"] == 63

    cal_rows = [json.loads(line) for line in (d1 / "cal.jsonl").read_text().splitlines() if line.strip()]
    test_rows = [json.loads(line) for line in (d1 / "test.jsonl").read_text().splitlines() if line.strip()]
    cal_texts = {exp07_dataset._normalize_text(r["text"]) for r in cal_rows}
    test_texts = {exp07_dataset._normalize_text(r["text"]) for r in test_rows}
    assert cal_texts.isdisjoint(test_texts)

    # All 10 policies represented evenly in test positives and hard negatives
    pos_counts = Counter(r["policy_id"] for r in test_rows if r["label"] == "POLICY_VIOLATION")
    hn_counts = Counter(r["policy_id"] for r in test_rows if r["label"] == "HARD_NEGATIVE")
    assert len(pos_counts) == 10 and all(v == 10 for v in pos_counts.values())
    assert len(hn_counts) == 10 and all(v == 10 for v in hn_counts.values())


def test_exp07_has_no_concept_lexicon_import():
    src_text = (REPO_ROOT / "src" / "nonattention" / "routers" / "baselines.py").read_text(encoding="utf-8")
    ds_text = (REPO_ROOT / "benchmarks" / "text" / "exp07_dataset.py").read_text(encoding="utf-8")
    assert "CONCEPT_LEXICON" not in src_text
    assert "CONCEPT_LEXICON" not in ds_text
    assert "lsh_constraints" not in src_text


def test_exp07_mock_end_to_end_all_baselines_and_charts(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    report = run_exp07_benchmark.run_benchmark(
        data_dir=data_dir,
        out_dir=out_dir,
        mock=True,
        cal_bg=60,
        test_bg=120,
    )
    expected = {
        "sigma_regex",
        "bm25_lexical",
        "embedding_only",
        "policy_prompted_e2b",
        "policy_prompted_e4b",
        "nonattention_cascade",
        "cascade_no_tier1",
        "cascade_tier2_cot",
    }
    assert set(report["metrics"].keys()) == expected
    assert report["repro_manifest"]["mock"] is True

    # Sigma regex should achieve 0 LLM calls and catch lexical rules cleanly without false positives
    sigma = report["metrics"]["sigma_regex"]
    assert sigma["true_http_llm_calls"] == 0
    assert sigma["hard_negative_fpr_pct"] == 0.0
    assert sigma["lexical_recall_pct"] >= 90.0

    # Artifacts generated and SVGs parse cleanly
    for fname in (
        "repro_manifest.json",
        "exp07_report.json",
        "exp07_summary.md",
        "exp07_pareto.svg",
        "exp07_breakdown.svg",
        "exp07_ablation.svg",
    ):
        assert (out_dir / fname).is_file()
    ET.fromstring((out_dir / "exp07_pareto.svg").read_text(encoding="utf-8"))
    ET.fromstring((out_dir / "exp07_breakdown.svg").read_text(encoding="utf-8"))
    ET.fromstring((out_dir / "exp07_ablation.svg").read_text(encoding="utf-8"))

    # Verify single-flush default, non-zero cascade token propagation, and per-arm checkpoints + resume
    from nonattention.routers.baselines import NonAttentionCascadeBaseline

    assert NonAttentionCascadeBaseline(client=None, embedder=None, verifier=None).batch_size == 0
    assert report["metrics"]["nonattention_cascade"]["total_prompt_tokens"] > 0
    assert report["metrics"]["nonattention_cascade"]["total_completion_tokens"] > 0
    for name in expected:
        assert (out_dir / "arms" / f"{name}.json").is_file()

    resumed = run_exp07_benchmark.run_benchmark(
        data_dir=data_dir,
        out_dir=out_dir,
        mock=True,
        resume=True,
        cal_bg=60,
        test_bg=120,
    )
    assert resumed["metrics"]["nonattention_cascade"] == report["metrics"]["nonattention_cascade"]
