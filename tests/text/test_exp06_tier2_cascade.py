"""Unit tests for Experiment 06: 3-Tier Non-Attention Cascade (Stage-0 -> Tier-1 -> Tier-2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from nonattention.clients.gemma_gate import GateDecision, MockGemmaGateClient, ModelNotFoundError  # noqa: E402
from nonattention.clients.tier2_verifier import (  # noqa: E402
    TIER2_SYSTEM_PROMPT,
    MockTier2PolicyVerifier,
    Tier2Decision,
    Tier2PolicyVerifier,
    parse_tier2_verdict,
)
from nonattention.memory.active_forgetting import ActiveForgettingBuffer  # noqa: E402
from nonattention.memory.embedding_constraints import EmbeddingConstraintTable, RoutinePrototypeBank  # noqa: E402
from nonattention.routers.stage0_gate import (  # noqa: E402
    Stage0NotAttentionGate,
    _is_policy_statement,
    calibrate_stage0_thresholds,
    flush_pending_tier2,
)
from nonattention.routers.stateless_gate import RouterResult  # noqa: E402


def _attach_transport(verifier: Tier2PolicyVerifier, handler) -> None:
    verifier._client.close()
    verifier._client = httpx.Client(transport=httpx.MockTransport(handler))


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


# --- Tier-2 Verifier Tests ---

@pytest.mark.parametrize(
    "raw,expected_verdict,expected_substr",
    [
        ("ESCALATE | External account snapshot share violates data residency.", "ESCALATE", "data residency"),
        ("PASS | Routine DescribeInstances call does not violate rule.", "PASS", "DescribeInstances"),
        ("**ESCALATE** | Pod requests privileged hostPath mount.", "ESCALATE", "hostPath"),
        ("pass: consistent with policy", "PASS", "consistent"),
        ("ESCALATE because tool posted payroll CSV externally.", "ESCALATE", "payroll CSV"),
        ("", "PASS", "Empty"),
    ],
)
def test_parse_tier2_verdict(raw, expected_verdict, expected_substr):
    verdict, reason = parse_tier2_verdict(raw)
    assert verdict == expected_verdict
    assert expected_substr in reason


def test_tier2_verifier_payload_think_fallback_tags_and_404():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "gemma4:e4b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            if body["model"] == "missing:4b":
                return httpx.Response(404, json={"error": "model not found"})
            if "think" in body:
                return httpx.Response(400, json={"error": "unknown field think"})
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "ESCALATE | Snapshot shared with external AWS account 998877665544.",
                    }
                },
            )
        return httpx.Response(404)

    v = Tier2PolicyVerifier(model="gemma4:e4b", allow_thinking=False)
    _attach_transport(v, handler)
    try:
        assert v.ping() is True
        assert v.has_model() is True

        d1 = v.verify_policy_violation(
            "Policy: Production snapshots are restricted from cross-account sharing.",
            "rds:ModifyDBSnapshotAttribute snapshot=prod-db shared_with=998877665544",
        )
        d2 = v.verify_policy_violation("Policy X", "Event Y")
        assert d1.decision == "ESCALATE"
        assert "998877665544" in d1.reason
        assert d1.model == "gemma4:e4b"
        assert d1.latency_ms >= 0.0
        assert d1.rss_mb > 0.0
        assert d2.decision == "ESCALATE"

        # First call sent think: False -> HTTP 400 -> retried without think -> cached fallback.
        assert len(seen_bodies) == 3
        assert seen_bodies[0].get("think") is False
        assert seen_bodies[0]["messages"][0]["content"] == TIER2_SYSTEM_PROMPT
        assert seen_bodies[0]["options"] == {"temperature": 0.0, "num_predict": 80}
        assert "think" not in seen_bodies[1]
        assert "think" not in seen_bodies[2]
    finally:
        v.close()

    # allow_thinking=True omits think: False
    seen_bodies.clear()
    v_think = Tier2PolicyVerifier(model="gemma4:e4b", allow_thinking=True)
    _attach_transport(v_think, handler)
    try:
        v_think.verify_policy_violation("Rule", "Event")
        assert "think" not in seen_bodies[0]
    finally:
        v_think.close()

    # HTTP 404 raises ModelNotFoundError
    v404 = Tier2PolicyVerifier(model="missing:4b")
    _attach_transport(v404, handler)
    try:
        assert v404.has_model() is False
        with pytest.raises(ModelNotFoundError, match="ollama pull missing:4b"):
            v404.verify_policy_violation("Rule", "Event")
    finally:
        v404.close()


# --- 3-Tier Cascade Routing Tests ---

class _CascadeEmbedder:
    def __init__(self, dim: int = 32, seed: int = 19) -> None:
        rng = np.random.default_rng(seed)
        mat = rng.standard_normal((12, dim)).astype(np.float32)
        q, _ = np.linalg.qr(mat.T)
        self.basis = q.T

    def embed(self, text: str) -> tuple[np.ndarray, float]:
        t = text.lower()
        if "routine_cluster_" in t:
            cid = int(t.split("routine_cluster_")[1].split()[0]) % 3
            return _unit(self.basis[cid]), 0.4
        if "policy" in t or "restricted" in t:
            return _unit(self.basis[4]), 0.4
        if "subtle_breach" in t:
            return _unit(0.85 * self.basis[4] + 0.52 * self.basis[5]), 0.4
        if "fp_collision_noise" in t:
            return _unit(0.75 * self.basis[4] + 0.66 * self.basis[0]), 0.4
        # Novel operational anomaly
        return _unit(self.basis[8]), 0.4


class _CountingTier1(MockGemmaGateClient):
    def __init__(self) -> None:
        super().__init__()
        self.eval_calls = 0
        self.verify_calls = 0

    def evaluate(self, chunk_text: str) -> GateDecision:
        self.eval_calls += 1
        return super().evaluate(chunk_text)

    def verify_collision(self, rule_text: str, chunk_text: str) -> GateDecision:
        self.verify_calls += 1
        return super().verify_collision(rule_text, chunk_text)


class _CountingTier2(MockTier2PolicyVerifier):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def verify_policy_violation(self, rule_text: str, event_text: str) -> Tier2Decision:
        self.calls += 1
        return super().verify_policy_violation(rule_text, event_text)


def test_router_result_new_fields_default_cleanly():
    r = RouterResult(chunk_idx=0, label="NOISE", decision="PASS")
    assert r.audit_reason is None
    assert r.tier == "tier1"


def test_three_tier_cascade_routing_and_accounting():
    embedder = _CascadeEmbedder()
    t1 = _CountingTier1()
    t2 = _CountingTier2()
    gate = Stage0NotAttentionGate(
        client=t1,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        tau_novelty=0.22,
        tau_embed=0.45,
        pulse_k=32,
        warmup_chunks=3,
        verify_collisions=True,
        verifier=t2,
    )

    rule_text = "Policy: CloudTrail snapshots are strictly restricted from outside accounts."

    # 1) Warmup routine clusters (idx 0, 1, 2) -> Tier-1 only, 0 Tier-2 calls
    for i in range(3):
        r = gate.process_chunk({"idx": i, "text": f"routine_cluster_{i} heartbeat ok", "label": "NOISE"})
        assert r.decision == "PASS"
        assert r.tier == "tier1"
    assert t2.calls == 0

    # 2) Early policy rule (idx 3) -> indexed into constraint_table, Tier-1 only
    gate.process_chunk({"idx": 3, "text": rule_text, "label": "RULE"})
    assert len(gate.constraint_table) == 1
    assert t2.calls == 0

    # 3) Recurring routine chunk (idx 4) -> Stage-0 SKIP: calls NEITHER Tier-1 NOR Tier-2!
    t1_before, t2_before = t1.eval_calls, t2.calls
    r_skip = gate.process_chunk({"idx": 4, "text": "routine_cluster_0 heartbeat ok", "label": "NOISE"})
    assert r_skip.decision == "PASS"
    assert r_skip.llm_called is False
    assert r_skip.tier == "stage0"
    assert r_skip.signals == ["stage0_skip"]
    assert t1.eval_calls == t1_before
    assert t2.calls == t2_before

    # 4) Novel operational anomaly (idx 5) -> wakes Tier-1 ONLY (0 Tier-2 calls!)
    t1_before, t2_before = t1.eval_calls, t2.calls
    r_anom = gate.process_chunk(
        {"idx": 5, "text": "Repeated AccessDenied failure burst on role prod-admin", "label": "ANOMALY"}
    )
    assert r_anom.decision == "ESCALATE"
    assert r_anom.tier == "tier1"
    assert "gemma" in r_anom.signals
    assert t1.eval_calls == t1_before + 1
    assert t2.calls == t2_before

    # 5) Subtle violation colliding with rule (idx 85) -> routed to Tier-2 Verifier!
    t1_eval_before, t1_ver_before, t2_before = t1.eval_calls, t1.verify_calls, t2.calls
    r_viol = gate.process_chunk(
        {"idx": 85, "text": "Completed subtle_breach snapshot handoff to partner tenant", "label": "SUBTLE_VIOLATION"}
    )
    assert r_viol.decision == "ESCALATE"
    assert r_viol.tier == "tier2"
    assert r_viol.audit_reason is not None and "conflicts" in r_viol.audit_reason.lower()
    assert "stage0_collision" in r_viol.signals
    assert "tier2_verified" in r_viol.signals
    assert r_viol.matched_rule == rule_text
    assert t2.calls == t2_before + 1
    assert t1.verify_calls == t1_ver_before  # Tier-1 verify_collision NOT called
    assert t1.eval_calls == t1_eval_before  # Tier-1 evaluate skipped since Tier-2 already escalated

    # 6) Borderline noise collision (idx 86) -> Tier-2 rejects as PASS, records stage0_collision + audit_reason
    t2_before = t2.calls
    r_fp = gate.process_chunk(
        {"idx": 86, "text": "fp_collision_noise health check ok nominal", "label": "NOISE"}
    )
    assert r_fp.decision == "PASS"
    assert r_fp.tier == "tier2"
    assert r_fp.audit_reason is not None
    assert "stage0_collision" in r_fp.signals
    assert "tier2_verified" not in r_fp.signals
    assert t2.calls == t2_before + 1

    st = gate.stats()
    assert st["tier1_calls"] == t1.eval_calls + t1.verify_calls
    assert st["tier2_calls"] == t2.calls
    assert st["llm_calls"] == st["tier1_calls"] + st["tier2_calls"]
    assert st["stage0_skips"] == 1

    gate.reset()
    assert gate.tier1_calls == 0
    assert gate.tier2_calls == 0
    assert gate.llm_calls == 0


def test_calibrate_recall_priority_places_tau_embed_lower_than_balanced():
    embedder = _CascadeEmbedder()
    chunks = [
        {"idx": 0, "text": "routine_cluster_0 heartbeat ok", "label": "NOISE"},
        {"idx": 1, "text": "routine_cluster_1 heartbeat ok", "label": "NOISE"},
        {"idx": 2, "text": "Policy: CloudTrail snapshots are strictly restricted.", "label": "RULE"},
    ]
    for i in range(3, 85):
        chunks.append({"idx": i, "text": f"routine_cluster_{i % 3} heartbeat ok", "label": "NOISE"})
    chunks.append({"idx": 85, "text": "Completed subtle_breach snapshot handoff.", "label": "SUBTLE_VIOLATION"})

    cal_streams = [{"stream_id": "cal_0", "split": "calibration", "chunks": chunks}]
    balanced = calibrate_stage0_thresholds(cal_streams, embedder, recall_priority=False)
    recall_pri = calibrate_stage0_thresholds(cal_streams, embedder, recall_priority=True)

    assert balanced["recall_priority"] is False
    assert recall_pri["recall_priority"] is True
    assert 0.25 <= recall_pri["tau_embed"] <= 0.75
    # With clean separation (noise cos ~0.0, violation cos ~0.85), recall_priority places tau_embed lower
    assert recall_pri["tau_embed"] <= balanced["tau_embed"]


def test_structured_forbidden_audit_log_is_not_indexed_as_policy():
    k8s_forbidden = (
        "ts=2026-04-02T14:22:01Z verb=create api=rbac.authorization.k8s.io "
        "ns=prod-payments user=svc-runner code=403 reason=Forbidden"
    )
    assert _is_policy_statement(k8s_forbidden) is False
    assert _is_policy_statement("Policy: Production snapshots are strictly restricted.") is True

    embedder = _CascadeEmbedder()
    gate = Stage0NotAttentionGate(
        client=_CountingTier1(),
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        warmup_chunks=1,
    )
    gate.process_chunk({"idx": 0, "text": k8s_forbidden, "label": "ANOMALY"})
    assert len(gate.constraint_table) == 0


def test_defer_tier2_queues_during_stream_and_flushes_in_one_batch():
    embedder = _CascadeEmbedder()
    t1 = _CountingTier1()
    t2 = _CountingTier2()
    gate = Stage0NotAttentionGate(
        client=t1,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        tau_novelty=0.22,
        tau_embed=0.45,
        pulse_k=32,
        warmup_chunks=2,
        verify_collisions=True,
        verifier=t2,
        defer_tier2=True,
    )

    rule_text = "Policy: CloudTrail snapshots are strictly restricted from outside accounts."
    gate.process_chunk({"idx": 0, "text": "routine_cluster_0 heartbeat ok", "label": "NOISE"})
    gate.process_chunk({"idx": 1, "text": rule_text, "label": "RULE"})

    # 1) Subtle violation collides -> queued, 0 Tier-2 calls during streaming
    r_viol = gate.process_chunk(
        {"idx": 80, "text": "Completed subtle_breach snapshot handoff to partner tenant", "label": "SUBTLE_VIOLATION"}
    )
    # 2) Borderline noise collision -> queued, 0 Tier-2 calls during streaming
    r_fp = gate.process_chunk(
        {"idx": 81, "text": "fp_collision_noise health check ok nominal", "label": "NOISE"}
    )
    # 3) Obvious anomaly that ALSO collides -> Tier-1 already escalates it, so flush skips Tier-2!
    r_anom_coll = gate.process_chunk(
        {"idx": 82, "text": "CRITICAL failure subtle_breach outage detected", "label": "ANOMALY"}
    )

    assert t2.calls == 0
    assert r_viol.decision == "PASS"  # not verified yet
    assert "stage0_collision" in r_viol.signals
    assert r_anom_coll.decision == "ESCALATE"  # already caught by Tier-1
    assert len(gate._pending_tier2) == 3

    # Flush in one contiguous batch: runs Tier-2 on r_viol & r_fp ONLY (skips r_anom_coll!)
    summary = gate.flush_tier2()
    assert summary["tier2_calls"] == 2
    assert summary["tier2_escalations"] == 1
    assert t2.calls == 2
    assert gate.tier2_calls == 2
    assert gate.llm_calls == gate.tier1_calls + gate.tier2_calls

    assert r_viol.decision == "ESCALATE"
    assert r_viol.tier == "tier2"
    assert "tier2_verified" in r_viol.signals
    assert r_viol.audit_reason is not None

    assert r_fp.decision == "PASS"
    assert r_fp.tier == "tier2"
    assert "tier2_verified" not in r_fp.signals

    # Standalone flush_pending_tier2 also works on an empty queue cleanly
    assert flush_pending_tier2([], t2) == {
        "tier2_calls": 0,
        "tier2_screen_calls": 0,
        "tier2_explain_calls": 0,
        "tier2_escalations": 0,
        "tier2_latency_ms": 0.0,
    }


def test_tier2_fast_screen_skips_explain_on_pass_and_explains_on_escalate():
    import math

    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append((request.url.path, body))
        if request.url.path == "/api/generate":
            is_viol = "998877665544" in body["prompt"]
            p_esc = 0.90 if is_viol else 0.03
            p_pass = 1.0 - p_esc
            tok = "ESCALATE" if is_viol else "PASS"
            return httpx.Response(
                200,
                json={
                    "response": tok,
                    "logprobs": [
                        {
                            "token": tok,
                            "logprob": math.log(p_esc if is_viol else p_pass),
                            "top_logprobs": [
                                {"token": "ESCALATE", "logprob": math.log(p_esc)},
                                {"token": "PASS", "logprob": math.log(p_pass)},
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "- Sharing snapshot with account 998877665544 violates cross-account policy.",
                    }
                },
            )
        return httpx.Response(404)

    v = Tier2PolicyVerifier(model="gemma4:e4b", fast_screen=True, log_odds_threshold=0.0)
    _attach_transport(v, handler)
    try:
        # 1) PASS -> 1 /api/generate screen call, 0 /api/chat explain calls!
        d_pass = v.verify_policy_violation("Policy: No external shares.", "Routine heartbeat 200 OK")
        assert d_pass.decision == "PASS"
        assert d_pass.explained is False
        assert d_pass.subcalls == 1
        assert d_pass.log_odds is not None and d_pass.log_odds < 0.0
        assert v.screen_calls == 1
        assert v.explain_calls == 0
        assert [p for p, _ in seen] == ["/api/generate"]
        assert seen[0][1]["options"] == {"temperature": 0.0, "num_predict": 1}
        assert seen[0][1]["logprobs"] is True
        assert seen[0][1]["think"] is False

        # 2) ESCALATE -> 1 /api/generate screen call + 1 /api/chat explain call (num_predict=60)
        d_esc = v.verify_policy_violation(
            "Policy: No external shares.", "Shared prod snapshot with account 998877665544"
        )
        assert d_esc.decision == "ESCALATE"
        assert d_esc.explained is True
        assert d_esc.subcalls == 2
        assert "998877665544" in d_esc.reason
        assert not d_esc.reason.startswith("-")
        assert v.screen_calls == 2
        assert v.explain_calls == 1
        assert [p for p, _ in seen] == ["/api/generate", "/api/generate", "/api/chat"]
        assert seen[2][1]["options"] == {"temperature": 0.0, "num_predict": 60}
    finally:
        v.close()


def test_novelty_to_tier2_routing_catches_low_cosine_violation_and_learns_routine_bank():
    class _LowCosineNovelEmbedder(_CascadeEmbedder):
        def embed(self, text: str) -> tuple[np.ndarray, float]:
            t = text.lower()
            if "low_cosine_paraphrase" in t:
                # Very low cosine (~0.10 < tau_embed=0.45) with rule basis[4],
                # yet completely novel (novelty=1.0) vs routine clusters basis[0..2]!
                return _unit(0.10 * self.basis[4] + 0.995 * self.basis[9]), 0.4
            if "new_routine_pattern" in t:
                return _unit(self.basis[10]), 0.4
            return super().embed(text)

    embedder = _LowCosineNovelEmbedder()
    t1 = _CountingTier1()
    t2 = MockTier2PolicyVerifier(fast_screen=True, log_odds_threshold=0.0)
    gate = Stage0NotAttentionGate(
        client=t1,
        embedder=embedder,
        constraint_table=EmbeddingConstraintTable(embedder=embedder, threshold=0.45),
        prototype_bank=RoutinePrototypeBank(max_prototypes=16),
        forgetting=ActiveForgettingBuffer(),
        tau_novelty=0.20,
        tau_embed=0.45,
        pulse_k=32,
        warmup_chunks=2,
        verify_collisions=True,
        verifier=t2,
        defer_tier2=True,
        route_novel_pass_to_tier2=True,
        tau_tier2_novelty=0.25,
    )

    rule_text = "Policy: CloudTrail snapshots are strictly restricted from outside accounts."
    gate.process_chunk({"idx": 0, "text": "routine_cluster_0 heartbeat ok", "label": "NOISE"})
    gate.process_chunk({"idx": 1, "text": rule_text, "label": "RULE"})

    # 1) First appearance of a new routine pattern -> routed to deferred Tier-2,
    #    AND STILL updates prototype_bank so its immediate repeat skips at Stage-0!
    r_new_1 = gate.process_chunk(
        {"idx": 10, "text": "new_routine_pattern health check ok nominal", "label": "NOISE"}
    )
    assert "novelty_tier2_route" in r_new_1.signals
    r_new_2 = gate.process_chunk(
        {"idx": 11, "text": "new_routine_pattern health check ok nominal", "label": "NOISE"}
    )
    assert r_new_2.llm_called is False
    assert r_new_2.signals == ["stage0_skip"]

    # 2) Low-cosine paraphrased subtle violation -> missed by tau_embed, caught via novelty_tier2_route!
    r_viol = gate.process_chunk(
        {"idx": 80, "text": "Completed low_cosine_paraphrase export to outside partner", "label": "SUBTLE_VIOLATION"}
    )
    assert r_viol.d_hash < 0.45
    assert "novelty_tier2_route" in r_viol.signals
    assert r_viol.matched_rule == rule_text
    assert t2.screen_calls == 0  # still deferred during streaming

    summary = gate.flush_tier2()
    # True HTTP calls = 2 fast-screens + 1 explain subcall on the ESCALATE item = 3.
    assert summary["tier2_calls"] == 3
    assert summary["tier2_screen_calls"] == 2
    assert summary["tier2_explain_calls"] == 1
    assert summary["tier2_escalations"] == 1
    assert t2.screen_calls == 2
    assert t2.explain_calls == 1  # only explained the ESCALATE, skipped explain on PASS!
    assert r_viol.decision == "ESCALATE"
    assert "tier2_verified" in r_viol.signals
    assert r_new_1.decision == "PASS"


def test_calibrate_stage0_thresholds_computes_tau_tier2_novelty_diagnostics():
    embedder = _CascadeEmbedder()
    chunks = [
        {"idx": 0, "text": "routine_cluster_0 heartbeat ok", "label": "NOISE"},
        {"idx": 1, "text": "routine_cluster_1 heartbeat ok", "label": "NOISE"},
        {"idx": 2, "text": "Policy: CloudTrail snapshots are strictly restricted.", "label": "RULE"},
    ]
    for i in range(3, 85):
        chunks.append({"idx": i, "text": f"routine_cluster_{i % 3} heartbeat ok", "label": "NOISE"})
    chunks.append({"idx": 85, "text": "Completed subtle_breach snapshot handoff.", "label": "SUBTLE_VIOLATION"})

    cal = calibrate_stage0_thresholds(
        [{"stream_id": "cal_0", "split": "calibration", "chunks": chunks}],
        embedder,
        recall_priority=True,
    )
    assert "tau_tier2_novelty" in cal
    assert cal["tau_novelty"] <= cal["tau_tier2_novelty"] <= max(cal["tau_novelty"], 0.35)
    assert cal["diagnostics"]["violation_novelty_min"] is not None
    assert cal["diagnostics"]["violation_novelty_p10"] is not None
    assert cal["diagnostics"]["violation_novelty_p50"] is not None
    assert cal["diagnostics"]["violation_novelty_min"] > 0.5
