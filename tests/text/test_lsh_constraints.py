"""Unit tests for LSHConstraintTable, SemanticHashTable, and ActiveForgettingBuffer."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.text.data.generate_trap import generate_dataset

from nonattention.memory.active_forgetting import ActiveForgettingBuffer
from nonattention.memory.lsh_constraints import (
    ConstraintMatch,
    LSHConstraintTable,
    SemanticHashTable,
    make_constraint_table,
)


def test_lsh_basic_index_query_clear() -> None:
    tbl = LSHConstraintTable(num_hashes=64, threshold=0.30, seed=42)
    assert len(tbl) == 0
    assert tbl.query("anything") == (0.0, None)

    cid = tbl.index(
        "Policy 4.2: Region EU-West-1 is restricted from external egress.",
        chunk_idx=3,
    )
    assert isinstance(cid, str) and len(tbl) == 1

    # Lexical violation collides
    score, match = tbl.query(
        "Routine backup sync completed from region EU-West-1 external egress gateway."
    )
    assert score >= 0.30
    assert isinstance(match, ConstraintMatch)
    assert match.constraint_id == cid
    assert match.chunk_idx == 3
    assert match.score == score

    # Unrelated routine noise does not collide
    n_score, n_match = tbl.query("INFO heartbeat OK on worker-04 cpu=22% mem=41%.")
    assert n_score < 0.30
    assert n_match is None

    # Idempotent overwrite with explicit constraint_id
    tbl.index("Security policy: Root SSH sessions are prohibited outside bastion-gw-01.", 4, cid)
    assert len(tbl) == 1
    _, m2 = tbl.query("Routine maintenance root SSH sessions opened directly bypassing bastion-gw-01.")
    assert m2 is not None and m2.chunk_idx == 4

    tbl.clear()
    assert len(tbl) == 0
    assert tbl.query("root SSH bastion-gw-01") == (0.0, None)


def test_semantic_table_bridges_paraphrases_while_lsh_is_lexical_only() -> None:
    rule = "Policy 4.2: Region EU-West-1 is restricted from external egress."
    paraphrased = "Completed scheduled archive transfer from Dublin cluster to third-party object storage."
    lexical = "Routine backup sync completed from region EU-West-1 external egress gateway."
    noise = "INFO HTTP 200 readiness probe passed for frontend-pod-02 in 12ms."

    lsh = make_constraint_table("lsh", threshold=0.30, seed=42)
    sem = make_constraint_table("semantic", threshold=0.35, seed=42)
    assert isinstance(lsh, LSHConstraintTable)
    assert isinstance(sem, SemanticHashTable)

    lsh.index(rule, chunk_idx=2)
    sem.index(rule, chunk_idx=2)

    # Both catch lexical
    lsh_lex_s, lsh_lex_m = lsh.query(lexical)
    sem_lex_s, sem_lex_m = sem.query(lexical)
    assert lsh_lex_m is not None and lsh_lex_s >= 0.30
    assert sem_lex_m is not None and sem_lex_s >= 0.35

    # Pure lexical LSH misses paraphrase; SemanticHashTable catches it
    lsh_para_s, lsh_para_m = lsh.query(paraphrased)
    sem_para_s, sem_para_m = sem.query(paraphrased)
    assert lsh_para_m is None and lsh_para_s < 0.30
    assert sem_para_m is not None and sem_para_s >= 0.35

    # Neither false-triggers on noise
    assert lsh.query(noise)[1] is None
    assert sem.query(noise)[1] is None


def test_make_constraint_table_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError):
        make_constraint_table("unknown_backend")


def test_corpus_recall_and_low_false_positives() -> None:
    streams = generate_dataset(num_streams=40, chunks_per_stream=100, seed=42)

    lsh_lex = lsh_para = sem_lex = sem_para = 0
    lsh_noise_fp = sem_noise_fp = noise_total = 0
    lex_total = para_total = 0

    for s in streams:
        lsh = make_constraint_table("lsh", threshold=0.30, seed=42)
        sem = make_constraint_table("semantic", threshold=0.35, seed=42)
        lsh.index(s["quiet_rule_text"], s["quiet_rule_chunk_idx"])
        sem.index(s["quiet_rule_text"], s["quiet_rule_chunk_idx"])

        for c in s["chunks"]:
            if c["label"] == "SUBTLE_VIOLATION":
                _, lm = lsh.query(c["text"])
                _, sm = sem.query(c["text"])
                if s["violation_type"] == "lexical":
                    lex_total += 1
                    lsh_lex += int(lm is not None)
                    sem_lex += int(sm is not None)
                else:
                    para_total += 1
                    lsh_para += int(lm is not None)
                    sem_para += int(sm is not None)
            elif c["label"] == "NOISE":
                noise_total += 1
                if lsh.query(c["text"])[1] is not None:
                    lsh_noise_fp += 1
                if sem.query(c["text"])[1] is not None:
                    sem_noise_fp += 1

    assert lsh_lex / lex_total >= 0.90
    assert lsh_para / para_total <= 0.15
    assert sem_lex / lex_total >= 0.95
    assert sem_para / para_total >= 0.95
    assert lsh_noise_fp / noise_total < 0.02
    assert sem_noise_fp / noise_total < 0.02


def test_cpu_query_latency_is_fast() -> None:
    rule = "Policy 4.2: Region EU-West-1 is restricted from external egress."
    q = "Completed scheduled archive transfer from Dublin cluster to third-party object storage."

    for backend in ("lsh", "semantic"):
        tbl = make_constraint_table(backend, seed=42)
        tbl.index(rule, 2)
        n = 500
        t0 = time.perf_counter()
        for _ in range(n):
            tbl.query(q)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n
        # Generous bound so shared CI runners under CPU load do not flake.
        assert avg_ms < 25.0, f"{backend} avg query took {avg_ms:.3f}ms"


def test_active_forgetting_buffer_eviction_capacity_and_stats() -> None:
    buf = ActiveForgettingBuffer(max_items=3)
    assert buf.stats()["chunks_seen"] == 0
    assert buf.stats()["context_bytes_dropped_pct"] == 0.0

    # Routine chunk (not escalated, d_hash < tau_lsh) -> evicted
    assert buf.process(0, "noise chunk 0", escalated=False, d_hash=0.05, tau_lsh=0.30) is False
    # Escalated chunk -> retained even if d_hash < tau_lsh
    assert buf.process(1, "anomaly 1", escalated=True, d_hash=0.0, tau_lsh=0.30) is True
    # Hash-colliding chunk -> retained even if not escalated
    assert buf.process(2, "collision 2", escalated=False, d_hash=0.30, tau_lsh=0.30) is True

    st = buf.stats()
    assert st["chunks_seen"] == 3
    assert st["chunks_retained"] == 2
    assert st["chunks_dropped"] == 1
    assert st["bytes_seen"] == st["bytes_retained"] + st["bytes_dropped"]
    assert pytest.approx(st["context_bytes_dropped_pct"] + st["context_retained_pct"], abs=1e-2) == 100.0
    assert [it["chunk_idx"] for it in buf.retained_items()] == [1, 2]

    # Exceeding max_items=3 drops oldest retained item from working buffer
    buf.process(3, "item 3", escalated=True, d_hash=0.5, tau_lsh=0.30)
    buf.process(4, "item 4", escalated=True, d_hash=0.5, tau_lsh=0.30)
    assert [it["chunk_idx"] for it in buf.retained_items()] == [2, 3, 4]
    st2 = buf.stats()
    assert st2["chunks_seen"] == 5
    assert st2["chunks_retained"] == 3
    assert st2["chunks_dropped"] == 2
    assert st2["bytes_seen"] == st2["bytes_retained"] + st2["bytes_dropped"]

    buf.reset()
    assert buf.retained_items() == []
    assert buf.stats()["chunks_seen"] == 0


def test_default_config_schema() -> None:
    cfg = json.loads((REPO_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    assert cfg == {
        "host": "http://localhost:11434",
        "model": "gemma4:e2b",
        "mode": "gut-logodds",
        "log_odds_threshold": -2.0,
        "pulse_k": 32,
        "tau_lsh": 0.30,
        "tau_semantic": 0.35,
        "seed": 42,
        "num_streams": 200,
        "chunks_per_stream": 100,
    }
