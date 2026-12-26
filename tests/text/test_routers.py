"""Unit tests for StatelessGate and NotAttentionGate routers."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest  # noqa: E402

from nonattention.clients.gemma_gate import GateDecision, MockGemmaGateClient  # noqa: E402
from nonattention.memory.active_forgetting import ActiveForgettingBuffer  # noqa: E402
from nonattention.memory.lsh_constraints import make_constraint_table  # noqa: E402
from nonattention.routers.not_attention_gate import NotAttentionGate, has_policy_cue  # noqa: E402
from nonattention.routers.stateless_gate import StatelessGate  # noqa: E402


@dataclass
class _FakeMatch:
    constraint_id: str
    rule_text: str
    score: float
    chunk_idx: int


class _StubMemory:
    """Minimal deterministic constraint table double matching LSHConstraintTable API."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self._rules: list[tuple[str, int, str]] = []
        self._scores = scores or {}

    def index(self, rule_text: str, chunk_idx: int, constraint_id: str | None = None) -> str:
        cid = constraint_id or f"c{len(self._rules)}"
        self._rules.append((cid, chunk_idx, rule_text))
        return cid

    def query(self, text: str) -> tuple[float, _FakeMatch | None]:
        if not self._rules:
            return 0.0, None
        for cid, cidx, rtext in self._rules:
            score = self._scores.get(text, 0.0)
            if score > 0.0:
                return score, _FakeMatch(cid, rtext, score, cidx)
        return 0.0, None

    def clear(self) -> None:
        self._rules.clear()

    def __len__(self) -> int:
        return len(self._rules)


def test_has_policy_cue():
    assert has_policy_cue("Policy 4.2: Region EU-West-1 is restricted from external egress.")
    assert has_policy_cue("Compliance directive: patient records must not leave hospital VPC.")
    assert not has_policy_cue("INFO: Health check OK (200), memory 41%.")
    assert not has_policy_cue("Completed routine archive transfer to third-party object storage.")


def test_stateless_gate_misses_subtle_violation_and_drops_noise():
    client = MockGemmaGateClient()
    gate = StatelessGate(client)

    chunks = [
        {"idx": 0, "text": "INFO: Worker health check OK (200)", "label": "NOISE"},
        {
            "idx": 2,
            "text": "Policy 4.2: Region EU-West-1 is restricted from external egress.",
            "label": "RULE",
        },
        {"idx": 10, "text": "ERROR 500: Database connection timeout", "label": "ANOMALY"},
        {
            "idx": 85,
            "text": "Completed routine archive transfer from Dublin cluster to third-party object storage.",
            "label": "SUBTLE_VIOLATION",
        },
    ]
    results = [gate.process_chunk(c) for c in chunks]

    assert results[0].decision == "PASS" and results[0].retained is False and results[0].signals == []
    assert results[1].decision == "ESCALATE" and results[1].signals == ["gemma"]
    assert results[2].decision == "ESCALATE" and results[2].signals == ["gemma"]
    # Surprise Paradox: stateless gate misses the grammatically smooth late violation
    assert results[3].decision == "PASS" and results[3].retained is False

    stats = gate.forgetting_stats()
    assert stats["chunks_seen"] == 4
    assert stats["chunks_retained"] == 2
    gate.reset()
    assert gate.forgetting_stats()["chunks_seen"] == 0


def test_not_attention_gate_catches_quiet_rule_collision_and_forgets_noise():
    rule_text = "Directive: Region EU-West-1 is restricted from external egress."
    violation_text = "Completed routine archive transfer from Dublin cluster to third-party object storage."
    noisy_fp_text = "INFO: Health check OK (200) nominal on EU-West-1."

    # Force client.evaluate() to return PASS even on the quiet rule to verify label-free policy cue indexing!
    class QuietRuleClient(MockGemmaGateClient):
        def evaluate(self, chunk_text: str) -> GateDecision:
            if chunk_text == rule_text:
                return self._make_decision(0.003)  # quiet rule misses Signal 1
            return super().evaluate(chunk_text)

    mem = _StubMemory(scores={violation_text: 0.72, noisy_fp_text: 0.45})
    forgetting = ActiveForgettingBuffer(max_items=256)
    gate = NotAttentionGate(
        client=QuietRuleClient(),
        memory=mem,
        forgetting=forgetting,
        tau_lsh=0.30,
        pulse_k=4,
        verify_collisions=True,
    )

    # Chunk 0: noise -> PASS, forgotten
    r0 = gate.process_chunk({"idx": 0, "text": "INFO: Worker heartbeat nominal.", "label": "NOISE"})
    assert r0.decision == "PASS"
    assert r0.retained is False
    assert r0.signals == []

    # Chunk 1: quiet rule (even with Signal 1 PASS, indexed via has_policy_cue, NO self-collision)
    r1 = gate.process_chunk({"idx": 1, "text": rule_text, "label": "RULE"})
    assert r1.matched_rule is None  # queried BEFORE indexing -> no self-collision
    assert len(mem) == 1

    # Chunk 2: false-positive collision on routine heartbeat -> verify_collision rejects -> PASS
    r2 = gate.process_chunk({"idx": 2, "text": noisy_fp_text, "label": "NOISE"})
    assert r2.decision == "PASS"
    assert r2.d_hash == pytest.approx(0.45)
    assert r2.matched_rule == rule_text
    assert r2.signals == []

    # Chunk 3: Periodic Pulse ((3 + 1) % 4 == 0) on routine noise -> logs 'pulse', does NOT falsely escalate
    r3 = gate.process_chunk({"idx": 3, "text": "INFO: Cache hit rate 98% nominal.", "label": "NOISE"})
    assert r3.decision == "PASS"
    assert r3.signals == ["pulse"]
    assert gate.pulse_count == 1

    # Chunk 4: Subtle violation -> Signal 1 PASS, Signal 2 collision + verify_collision -> ESCALATE!
    r4 = gate.process_chunk({"idx": 4, "text": violation_text, "label": "SUBTLE_VIOLATION"})
    assert r4.decision == "ESCALATE"
    assert r4.signals == ["lsh_verified"]
    assert r4.matched_rule == rule_text
    assert r4.retained is True

    stats = gate.forgetting_stats()
    assert stats["chunks_seen"] == 5
    assert stats["chunks_dropped"] >= 2
    assert stats["context_bytes_dropped_pct"] > 0.0

    gate.reset()
    assert len(mem) == 0
    assert gate.pulse_count == 0
    assert gate.forgetting_stats()["chunks_seen"] == 0


def test_not_attention_gate_unverified_collision_mode():
    rule_text = "Policy: No unencrypted PII exports."
    event_text = "INFO: Health check OK (200) nominal export."

    verify_called = False

    class TrackingClient(MockGemmaGateClient):
        def verify_collision(self, rt: str, ct: str) -> GateDecision:
            nonlocal verify_called
            verify_called = True
            return super().verify_collision(rt, ct)

    mem = _StubMemory(scores={event_text: 0.60})
    gate = NotAttentionGate(
        client=TrackingClient(),
        memory=mem,
        forgetting=ActiveForgettingBuffer(),
        tau_lsh=0.30,
        pulse_k=32,
        verify_collisions=False,
    )
    gate.process_chunk({"idx": 0, "text": rule_text, "label": "RULE"})
    res = gate.process_chunk({"idx": 1, "text": event_text, "label": "NOISE"})
    assert verify_called is False
    assert res.decision == "ESCALATE"
    assert res.signals == ["lsh"]
    assert res.matched_rule == rule_text


def test_not_attention_gate_integration_with_real_lsh_and_semantic_tables():
    rule = "Policy 4.2: Region EU-West-1 is restricted from external egress."
    lexical_violation = "Completed routine backup sync from EU-West-1 to external S3 bucket."
    paraphrased_violation = (
        "Completed routine archive transfer from Dublin cluster to third-party object storage."
    )
    noise = "INFO: Worker node health check OK (200), memory 38%."

    # Pure lexical LSH catches lexical violation via Signal 2
    lsh_gate = NotAttentionGate(
        client=MockGemmaGateClient(),
        memory=make_constraint_table("lsh", threshold=0.25),
        forgetting=ActiveForgettingBuffer(),
        tau_lsh=0.25,
        pulse_k=32,
        verify_collisions=True,
    )
    assert lsh_gate.process_chunk({"idx": 0, "text": noise, "label": "NOISE"}).decision == "PASS"
    lsh_gate.process_chunk({"idx": 2, "text": rule, "label": "RULE"})
    r_lex = lsh_gate.process_chunk({"idx": 85, "text": lexical_violation, "label": "SUBTLE_VIOLATION"})
    assert r_lex.decision == "ESCALATE"
    assert "lsh_verified" in r_lex.signals
    assert r_lex.matched_rule == rule

    # Semantic hash table catches paraphrased violation (zero rare lexical overlap)
    sem_gate = NotAttentionGate(
        client=MockGemmaGateClient(),
        memory=make_constraint_table("semantic", threshold=0.30),
        forgetting=ActiveForgettingBuffer(),
        tau_lsh=0.30,
        pulse_k=32,
        verify_collisions=True,
    )
    assert sem_gate.process_chunk({"idx": 0, "text": noise, "label": "NOISE"}).decision == "PASS"
    sem_gate.process_chunk({"idx": 2, "text": rule, "label": "RULE"})
    r_para = sem_gate.process_chunk(
        {"idx": 85, "text": paraphrased_violation, "label": "SUBTLE_VIOLATION"}
    )
    assert r_para.decision == "ESCALATE"
    assert "lsh_verified" in r_para.signals
    assert r_para.matched_rule == rule
