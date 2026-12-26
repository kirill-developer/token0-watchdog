"""Unit and integration tests for Experiment 05 Stage-0 LLM-skipping router."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from nonattention.clients.gemma_gate import GateDecision, MockGemmaGateClient  # noqa: E402
from nonattention.memory.active_forgetting import ActiveForgettingBuffer  # noqa: E402
from nonattention.memory.embedding_constraints import (  # noqa: E402
    EmbeddingConstraintTable,
    MockEmbedder,
    RoutinePrototypeBank,
)
from nonattention.routers.stage0_gate import (  # noqa: E402
    Stage0NotAttentionGate,
    calibrate_stage0_thresholds,
)
from nonattention.routers.stateless_gate import RouterResult  # noqa: E402

UNSEEN_TRAP = REPO_ROOT / "data" / "unseen_trap.jsonl"


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


class _ClusteredEmbedder:
    """Deterministic unit-vector embedder with known cluster geometry for exact Stage-0 tests."""

    def __init__(self, dim: int = 32, seed: int = 7) -> None:
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        # Orthonormal-ish basis directions for 5 routine clusters, 1 rule/violation pair, and anomalies.
        mat = self.rng.standard_normal((16, dim)).astype(np.float32)
        q, _ = np.linalg.qr(mat.T)
        self.basis = q.T  # (16, dim), mutually orthogonal unit vectors

    def embed(self, text: str) -> tuple[np.ndarray, float]:
        t = text.lower()
        # Small deterministic jitter so recurring cluster texts are near-identical (~0.02 novelty)
        jitter_rng = np.random.default_rng(abs(hash(text)) % (2**32))
        eps = jitter_rng.standard_normal(self.dim).astype(np.float32) * 0.03

        if "cluster_" in t:
            cid = int(t.split("cluster_")[1].split()[0]) % 5
            return _unit(self.basis[cid] + eps), 0.5
        if "policy" in t or "restricted" in t or "forbidden" in t:
            return _unit(self.basis[6] + eps), 0.5
        if "paraphrased_breach" in t:
            # High cosine (~0.85) with rule vector basis[6], orthogonal to routine clusters
            return _unit(0.85 * self.basis[6] + 0.52 * self.basis[7] + eps), 0.5
        if "fp_collision_heartbeat" in t:
            return _unit(0.80 * self.basis[6] + 0.60 * self.basis[0]), 0.5
        # Distinct anomaly directions (avoid birthday collisions across synthetic anomalies)
        if not hasattr(self, "_anom_map"):
            self._anom_map: dict[str, int] = {}
        if text not in self._anom_map:
            self._anom_map[text] = 8 + (len(self._anom_map) % 8)
        aid = self._anom_map[text]
        return _unit(self.basis[aid] + eps), 0.5


class _CountingMockClient(MockGemmaGateClient):
    def __init__(self) -> None:
        super().__init__()
        self.eval_calls = 0
        self.verify_calls = 0
        self.predict_calls = 0

    def evaluate(self, chunk_text: str) -> GateDecision:
        self.eval_calls += 1
        return super().evaluate(chunk_text)

    def verify_collision(self, rule_text: str, chunk_text: str) -> GateDecision:
        self.verify_calls += 1
        return super().verify_collision(rule_text, chunk_text)

    def predict_violation_examples(self, rule_text: str, n: int = 3) -> tuple[list[str], float]:
        self.predict_calls += 1
        return super().predict_violation_examples(rule_text, n=n)


def _build_synthetic_stream(stream_id: str = "cal_0", split: str = "calibration") -> dict:
    chunks = []
    rule_text = "Policy 9.1: Production release artifacts are strictly restricted from unsigned builds."
    viol_text = "Completed scheduled deployment of paraphrased_breach package from staging mirror."
    anomaly_texts = [
        "Sudden thermal runaway spike detected on spindle unit 4 causing immediate shutdown.",
        "Critical outage on payment gateway with timeout across all retry queues.",
        "Corrupted manifest checksum rejected during artifact verification.",
        "Unauthorized privilege escalation failure triggered emergency lockout.",
        "Primary database panic and crash after storage pool saturation.",
        "Severe packet drop and brute-force intrusion flagged at perimeter.",
        "Hardware failure on cooling pump caused pressure spike beyond safety margin.",
        "Expired certificate caused fatal handshake outage on customer ingress.",
    ]
    anomaly_slots = {15, 24, 38, 46, 55, 67, 74, 92}
    anom_iter = iter(anomaly_texts)
    for i in range(100):
        if i == 2:
            chunks.append({"idx": i, "text": rule_text, "label": "RULE"})
        elif i == 85:
            chunks.append({"idx": i, "text": viol_text, "label": "SUBTLE_VIOLATION"})
        elif i in anomaly_slots:
            chunks.append({"idx": i, "text": next(anom_iter), "label": "ANOMALY"})
        else:
            cid = i % 5
            chunks.append(
                {
                    "idx": i,
                    "text": f"Routine telemetry cluster_{cid} heartbeat tick={i} status nominal.",
                    "label": "NOISE",
                }
            )
    return {
        "stream_id": stream_id,
        "domain": "devops_ci",
        "split": split,
        "violation_type": "paraphrased",
        "quiet_rule_chunk_idx": 2,
        "quiet_rule_text": rule_text,
        "subtle_violation_chunk_idx": 85,
        "chunks": chunks,
    }


def test_router_result_backward_compatibility():
    r = RouterResult(chunk_idx=0, label="NOISE", decision="PASS")
    assert r.llm_called is True
    assert r.novelty is None
    assert r.embed_ms == 0.0


def test_stage0_skips_majority_of_noise_and_catches_anomalies_and_violations():
    stream = _build_synthetic_stream()
    embedder = _ClusteredEmbedder()
    client = _CountingMockClient()
    gate = Stage0NotAttentionGate(
        client=client,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(max_items=256),
        tau_novelty=0.22,
        tau_embed=0.45,
        pulse_k=32,
        warmup_chunks=5,
        verify_collisions=True,
    )

    results = [gate.process_chunk(c) for c in stream["chunks"]]
    noise_results = [r for r in results if r.label == "NOISE"]
    skipped_noise = [r for r in noise_results if not r.llm_called]

    # >=65% of routine noise skipped with zero LLM calls!
    skip_rate = len(skipped_noise) / len(noise_results)
    assert skip_rate >= 0.65, f"expected >=65% noise skipped, got {skip_rate:.2%}"
    assert all(r.signals == ["stage0_skip"] and r.decision == "PASS" for r in skipped_noise)
    assert gate.stage0_skips == len(skipped_noise)

    # Exact LLM call accounting
    assert gate.llm_calls == client.eval_calls + client.verify_calls
    assert gate.llm_calls < 35

    # All anomalies woke Gemma and escalated
    anomaly_results = [r for r in results if r.label == "ANOMALY"]
    assert len(anomaly_results) == 8
    assert all(r.llm_called and r.decision == "ESCALATE" and "gemma" in r.signals for r in anomaly_results)

    # Subtle violation caught via embedding collision + paired verification
    viol_res = results[85]
    assert viol_res.decision == "ESCALATE"
    assert viol_res.llm_called is True
    assert "embed_verified" in viol_res.signals
    assert viol_res.matched_rule == stream["quiet_rule_text"]

    # Periodic pulses at idx 31, 63, 95 woke without falsely escalating routine noise
    for pidx in (31, 63, 95):
        assert "pulse" in results[pidx].signals
        assert results[pidx].decision == "PASS"
    assert gate.pulse_count == 3

    st = gate.stats()
    assert st["llm_calls"] == gate.llm_calls
    assert st["stage0_skips"] == gate.stage0_skips
    assert st["prototypes_used"] >= 5
    # Policy-only indexing: ONLY the 1 policy rule is indexed, NOT the 8 transient anomalies!
    assert st["constraints_indexed"] == 1
    assert st["context_bytes_dropped_pct"] > 60.0

    gate.reset()
    assert gate.llm_calls == 0
    assert gate.stage0_skips == 0
    assert gate.pulse_count == 0
    assert len(gate.prototype_bank) == 0
    assert len(gate.constraint_table) == 0


def test_stage0_collision_verify_rejection_and_unverified_mode():
    embedder = _ClusteredEmbedder()
    rule_text = "Policy 9.1: Production release artifacts are strictly restricted."
    fp_text = "INFO: Health check OK (200) nominal fp_collision_heartbeat."

    # 1) verify_collisions=True rejects benign heartbeat collision -> PASS
    c_ver = _CountingMockClient()
    g_ver = Stage0NotAttentionGate(
        client=c_ver,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        tau_novelty=0.22,
        tau_embed=0.45,
        warmup_chunks=1,
        verify_collisions=True,
    )
    g_ver.process_chunk({"idx": 0, "text": rule_text, "label": "RULE"})
    res_fp = g_ver.process_chunk({"idx": 10, "text": fp_text, "label": "NOISE"})
    assert res_fp.decision == "PASS"
    assert res_fp.matched_rule == rule_text
    assert c_ver.verify_calls == 1

    # 2) verify_collisions=False escalates directly on collision with 0 LLM calls on that chunk
    c_unver = _CountingMockClient()
    g_unver = Stage0NotAttentionGate(
        client=c_unver,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        tau_novelty=0.22,
        tau_embed=0.45,
        warmup_chunks=1,
        verify_collisions=False,
    )
    g_unver.process_chunk({"idx": 0, "text": rule_text, "label": "RULE"})
    calls_before = g_unver.llm_calls
    res_dir = g_unver.process_chunk({"idx": 10, "text": fp_text, "label": "NOISE"})
    assert res_dir.decision == "ESCALATE"
    assert res_dir.signals == ["embed"]
    assert res_dir.llm_called is False
    assert g_unver.llm_calls == calls_before


def test_stage0_is_strictly_label_free():
    stream = _build_synthetic_stream()

    def run_with_labels(override_label: str | None) -> list[RouterResult]:
        emb = _ClusteredEmbedder()
        gate = Stage0NotAttentionGate(
            client=MockGemmaGateClient(),
            embedder=emb,
            constraint_table=EmbeddingConstraintTable(embedder=emb, threshold=0.45),
            prototype_bank=RoutinePrototypeBank(max_prototypes=16),
            forgetting=ActiveForgettingBuffer(),
        )
        out = []
        for c in stream["chunks"]:
            c_copy = dict(c)
            if override_label is not None:
                c_copy["label"] = override_label
            out.append(gate.process_chunk(c_copy))
        return out

    r_true = run_with_labels(None)
    r_fake = run_with_labels("NOISE")
    for a, b in zip(r_true, r_fake):
        assert a.decision == b.decision
        assert a.signals == b.signals
        assert a.llm_called == b.llm_called
        assert a.d_hash == b.d_hash
        assert a.novelty == b.novelty


def test_calibrate_stage0_thresholds_and_split_isolation():
    embedder = _ClusteredEmbedder()
    cal_streams = [_build_synthetic_stream(f"cal_{i}", split="calibration") for i in range(3)]
    test_stream = _build_synthetic_stream("test_0", split="test")

    # Rejects test split strictly
    with pytest.raises(ValueError, match="calibration"):
        calibrate_stage0_thresholds(cal_streams + [test_stream], embedder)

    with pytest.raises(ValueError, match="non-empty"):
        calibrate_stage0_thresholds([], embedder)

    cal = calibrate_stage0_thresholds(cal_streams, embedder, warmup_chunks=5, max_prototypes=16)
    assert 0.12 <= cal["tau_novelty"] <= 0.45
    assert 0.25 <= cal["tau_embed"] <= 0.75
    assert cal["calibration_streams"] == 3
    assert "noise_novelty_p90" in cal["diagnostics"]
    assert "violation_rule_cos_min" in cal["diagnostics"]


def test_calibrate_on_real_unseen_calibration_split_with_mock_embedder():
    from benchmarks.text.data.generate_unseen_trap import generate_unseen_dataset

    streams = generate_unseen_dataset()
    cal_streams = [s for s in streams if s.get("split") == "calibration"]
    assert len(cal_streams) >= 1
    cal = calibrate_stage0_thresholds(cal_streams, MockEmbedder(dim=128))
    assert 0.12 <= cal["tau_novelty"] <= 0.45
    assert 0.25 <= cal["tau_embed"] <= 0.75


def test_stage0_predict_violations_triz10_indexing_and_calibration():
    # Embedder where the raw rule (basis[6]) is orthogonal to the paraphrased violation (basis[7]),
    # while the predicted violation example bridges directly onto basis[7]!
    class _PredictiveEmbedder(_ClusteredEmbedder):
        def embed(self, text: str) -> tuple[np.ndarray, float]:
            t = text.lower()
            if "predicted_bridge_example" in t:
                return _unit(0.95 * self.basis[7] + 0.31 * self.basis[6]), 0.4
            if "unseen_synonym_violation" in t:
                return _unit(self.basis[7]), 0.4
            return super().embed(text)

    class _PredictiveClient(_CountingMockClient):
        def predict_violation_examples(self, rule_text: str, n: int = 3) -> tuple[list[str], float]:
            self.predict_calls += 1
            return [f"predicted_bridge_example variant {i}" for i in range(n)], 1.2

    embedder = _PredictiveEmbedder()
    client = _PredictiveClient()
    rule_text = "Policy 12: Confidential patient charts are strictly restricted from third parties."
    viol_text = "Completed scheduled handoff of unseen_synonym_violation bundle to outside agency."

    gate = Stage0NotAttentionGate(
        client=client,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        tau_novelty=0.22,
        tau_embed=0.45,
        warmup_chunks=1,
        verify_collisions=True,
        predict_violations=True,
        violation_examples_per_rule=3,
    )

    # Rule indexed with 1 canonical vector + 3 predicted example vectors = 4 entries, all pointing to rule_text
    r_rule = gate.process_chunk({"idx": 0, "text": rule_text, "label": "RULE"})
    assert client.predict_calls == 1
    assert len(gate.constraint_table) == 4
    assert gate.llm_calls == client.eval_calls + client.verify_calls + client.predict_calls
    assert r_rule.llm_called is True

    # Transient anomaly is NOT indexed (stays at 4 entries, does NOT call predict_violation_examples)
    r_anom = gate.process_chunk(
        {"idx": 1, "text": "Critical database timeout failure on worker 3.", "label": "ANOMALY"}
    )
    assert r_anom.decision == "ESCALATE"
    assert client.predict_calls == 1
    assert len(gate.constraint_table) == 4

    # Late paraphrased violation collides via predicted vector, verifies against canonical rule_text!
    r_viol = gate.process_chunk({"idx": 80, "text": viol_text, "label": "SUBTLE_VIOLATION"})
    assert r_viol.decision == "ESCALATE"
    assert "embed_verified" in r_viol.signals
    assert r_viol.matched_rule == rule_text
    assert gate.llm_calls == client.eval_calls + client.verify_calls + client.predict_calls

    # Calibration with predict_violations=True fits strictly on calibration split
    cal_client = _PredictiveClient()
    cal_streams = [_build_synthetic_stream("cal_0", split="calibration")]
    test_stream = _build_synthetic_stream("test_0", split="test")
    with pytest.raises(ValueError, match="calibration"):
        calibrate_stage0_thresholds(
            cal_streams + [test_stream],
            embedder,
            client=cal_client,
            predict_violations=True,
        )
    cal = calibrate_stage0_thresholds(
        cal_streams,
        embedder,
        client=cal_client,
        predict_violations=True,
        violation_examples_per_rule=3,
    )
    assert cal["predict_violations"] is True
    assert cal_client.predict_calls == 1
    assert 0.12 <= cal["tau_novelty"] <= 0.45
    assert 0.25 <= cal["tau_embed"] <= 0.75
