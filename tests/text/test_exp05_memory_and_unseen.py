"""Unit tests for Experiment 05 unseen dataset and open-domain embedding memory."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.text.data.generate_unseen_trap import DOMAINS, generate_unseen_dataset

from nonattention.memory.embedding_constraints import (
    EmbeddingConstraintTable,
    EmbedModelNotFoundError,
    MockEmbedder,
    OllamaEmbedder,
    RoutinePrototypeBank,
)
from nonattention.memory.lsh_constraints import _STOPWORDS, _TOKEN_RE, ConstraintMatch
from nonattention.routers.not_attention_gate import has_policy_cue

_SEVERITY_PREFIX_RE = re.compile(r"\b(INFO|WARN|WARNING|ERROR|CRITICAL|ALERT|FATAL)\b")


def test_unseen_dataset_structure_splits_and_no_severity_prefixes() -> None:
    streams = generate_unseen_dataset(num_streams=20, chunks_per_stream=100, seed=1337)
    assert streams == generate_unseen_dataset(num_streams=20, chunks_per_stream=100, seed=1337)
    assert len(streams) == 20

    cal = [s for s in streams if s["split"] == "calibration"]
    tst = [s for s in streams if s["split"] == "test"]
    assert len(cal) == 5
    assert len(tst) == 15
    assert set(s["domain"] for s in cal) == set(DOMAINS)
    assert Counter(s["domain"] for s in streams) == {d: 5 for d in DOMAINS}

    # No rule reuse between calibration and held-out test splits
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
        assert has_policy_cue(s["quiet_rule_text"]), f"Rule lacks policy cue: {s['quiet_rule_text']}"

        # Zero shared rare/content words between rule and paraphrased violation
        r_toks = set(_TOKEN_RE.findall(s["quiet_rule_text"].lower())) - _STOPWORDS
        v_text = chunks[v_idx]["text"]
        v_toks = set(_TOKEN_RE.findall(v_text.lower())) - _STOPWORDS
        assert not (r_toks & v_toks), f"{s['stream_id']} shares {r_toks & v_toks}"

        for c in chunks:
            assert not _SEVERITY_PREFIX_RE.search(c["text"]), (
                f"Severity prefix found in {s['stream_id']} chunk {c['idx']}: {c['text']}"
            )
            if c["label"] == "NOISE":
                assert not has_policy_cue(c["text"]), (
                    f"Noise chunk triggered policy cue: {c['text']}"
                )


def test_unseen_cli_writes_valid_jsonl(tmp_path: Path) -> None:
    out_file = tmp_path / "unseen.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "text" / "data" / "generate_unseen_trap.py"),
            "--out",
            str(out_file),
            "--seed",
            "1337",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote 20 unseen streams" in proc.stdout
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 20
    assert rows[0]["split"] == "calibration"
    assert rows[5]["split"] == "test"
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


def test_ollama_embedder_http_and_404() -> None:
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "all-minilm:latest"}]})
        if request.url.path == "/api/embed":
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if body["model"] == "missing-model":
                return httpx.Response(404, json={"error": "model not found"})
            inp = body["input"]
            if isinstance(inp, list):
                return httpx.Response(
                    200,
                    json={"embeddings": [[3.0, 4.0, 0.0], [0.0, 5.0, 0.0]]},
                )
            return httpx.Response(200, json={"embeddings": [[3.0, 4.0, 0.0]]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    emb = OllamaEmbedder(model="all-minilm", transport=transport)
    assert emb.ping() is True
    assert emb.has_model() is True

    vec, ms = emb.embed("hello world")
    assert vec.dtype == np.float32
    assert vec.shape == (3,)
    assert np.allclose(vec, np.array([0.6, 0.8, 0.0], dtype=np.float32))
    assert ms >= 0.0
    assert seen_payloads[-1]["model"] == "all-minilm"

    mat, batch_ms = emb.embed_batch(["a", "b"])
    assert mat.shape == (2, 3)
    assert np.allclose(np.linalg.norm(mat, axis=1), np.ones(2, dtype=np.float32))
    assert batch_ms >= 0.0

    # Missing model raises EmbedModelNotFoundError on HTTP 404
    missing = OllamaEmbedder(model="missing-model", transport=transport)
    assert missing.has_model() is False
    with pytest.raises(EmbedModelNotFoundError, match="ollama pull missing-model"):
        missing.embed("test")


def test_embedding_constraint_table_index_query_and_clear() -> None:
    emb = MockEmbedder(dim=128)
    tbl = EmbeddingConstraintTable(emb, threshold=0.45)
    assert len(tbl) == 0
    assert tbl.query("anything") == (0.0, None)

    v_rule = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cid = tbl.index("Policy forbids Friday deploys.", chunk_idx=2, vec=v_rule)
    assert len(tbl) == 1

    # Similar pre-computed vector hits
    v_hit = np.array([0.9, 0.43589, 0.0, 0.0], dtype=np.float32)
    score, match = tbl.query("Friday ship", vec=v_hit)
    assert score >= 0.85
    assert isinstance(match, ConstraintMatch)
    assert match.constraint_id == cid
    assert match.chunk_idx == 2

    # Orthogonal vector misses
    v_miss = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    m_score, m_match = tbl.query("unrelated", vec=v_miss)
    assert m_score == pytest.approx(0.0, abs=1e-5)
    assert m_match is None

    # Text-only path (auto-embeds via MockEmbedder)
    tbl2 = EmbeddingConstraintTable(emb, threshold=0.45)
    tbl2.index("Artifact cache mirror synced wheel packages.", chunk_idx=1)
    s2, match2 = tbl2.query("Artifact cache mirror synced wheel packages cleanly.")
    assert match2 is not None and s2 >= 0.45

    tbl.clear()
    assert len(tbl) == 0


def test_embedding_constraint_table_query_top_k() -> None:
    emb = MockEmbedder(dim=128)
    tbl = EmbeddingConstraintTable(emb, threshold=0.80)

    # 1. Empty table or non-positive k returns []
    assert tbl.query_top_k("anything", k=1) == []
    assert tbl.query_top_k("anything", k=0) == []

    # 2. Returns closest rule even when score < self.threshold
    r1 = "Policy A: prohibit public RDS snapshots."
    r2 = "Policy B: forbid privileged pods."
    # Two expanded vectors sharing r1 (scores 0.25 and 0.60 against [1,0,0,0])
    tbl.index(r1, chunk_idx=2, vec=np.array([0.25, 0.9682, 0.0, 0.0], dtype=np.float32), constraint_id="r1_base")
    tbl.index(r1, chunk_idx=2, vec=np.array([0.60, 0.80, 0.0, 0.0], dtype=np.float32), constraint_id="r1_exp")
    # Distinct rule r2 (score 0.40 against [1,0,0,0])
    tbl.index(r2, chunk_idx=4, vec=np.array([0.40, 0.0, 0.9165, 0.0], dtype=np.float32), constraint_id="r2_base")

    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Standard query misses because 0.60 < 0.80 threshold
    raw_score, match = tbl.query("event", vec=q)
    assert raw_score == pytest.approx(0.60, abs=1e-3)
    assert match is None

    # query_top_k(k=1) ignores threshold and returns best vector for r1
    top1 = tbl.query_top_k("event", k=1, vec=q)
    assert len(top1) == 1
    assert top1[0].rule_text == r1
    assert top1[0].constraint_id == "r1_exp"
    assert top1[0].score == pytest.approx(0.60, abs=1e-3)

    # 3. query_top_k(k=2) deduplicates r1 entries and sorts descending by score
    top2 = tbl.query_top_k("event", k=2, vec=q)
    assert len(top2) == 2
    assert [m.rule_text for m in top2] == [r1, r2]
    assert top2[0].score > top2[1].score
    assert top2[1].constraint_id == "r2_base"
    assert top2[1].score == pytest.approx(0.40, abs=1e-3)

    # Zero-norm query vector returns []
    assert tbl.query_top_k("zero", k=2, vec=np.zeros(4, dtype=np.float32)) == []


def test_routine_prototype_bank_collapses_routine_novelty_and_lru_evicts() -> None:
    bank = RoutinePrototypeBank(max_prototypes=2, lr=0.25)
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1_near = np.array([0.99, 0.14, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    # Empty bank -> novelty 1.0
    assert bank.novelty(v1) == 1.0

    bank.update(v1, merge_novelty_threshold=0.20)
    assert len(bank) == 1
    assert bank.novelty(v1) == pytest.approx(0.0, abs=1e-5)
    assert bank.novelty(v1_near) < 0.05
    assert bank.novelty(v2) == pytest.approx(1.0, abs=1e-5)

    # Near vector merges into v1 via EMA rather than allocating a new slot
    bank.update(v1_near, merge_novelty_threshold=0.20)
    assert len(bank) == 1
    assert bank.novelty(v1_near) < 0.02

    # Distinct cluster adds slot 2; touching v1 makes v2 LRU
    bank.update(v2, merge_novelty_threshold=0.20)
    assert len(bank) == 2
    bank.update(v1, merge_novelty_threshold=0.20)  # refreshes v1

    # Third distinct vector evicts LRU (v2), keeping v1 and v3
    bank.update(v3, merge_novelty_threshold=0.20)
    assert len(bank) == 2
    assert bank.novelty(v1) < 0.05
    assert bank.novelty(v3) == pytest.approx(0.0, abs=1e-5)
    assert bank.novelty(v2) > 0.9

    # Real routine prose stream collapses novelty with MockEmbedder while anomalies stay high
    emb = MockEmbedder(dim=128)
    streams = generate_unseen_dataset(num_streams=4, chunks_per_stream=100, seed=1337)
    b2 = RoutinePrototypeBank(max_prototypes=16, lr=0.25)
    late_noise_novs = []
    late_anom_novs = []
    for c in streams[0]["chunks"]:
        vec, _ = emb.embed(c["text"])
        nov = b2.novelty(vec)
        if c["idx"] >= 20:
            if c["label"] == "NOISE":
                late_noise_novs.append(nov)
            elif c["label"] == "ANOMALY":
                late_anom_novs.append(nov)
        if c["label"] == "NOISE":
            b2.update(vec, merge_novelty_threshold=0.22)

    assert np.median(late_noise_novs) < 0.10
    assert min(late_anom_novs) > 0.50

    bank.clear()
    assert len(bank) == 0
