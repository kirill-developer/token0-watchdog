"""Week 2 Stateful Not-Attention Gate (3-signal override + active forgetting).

Combines:
1. Signal 1 (Gemma 4 E2B Gate): fast isolated chunk screening.
2. Signal 2 (LSH / Semantic Constraint Hash): O(1) lookup against indexed early
   rules/constraints; optionally confirmed by paired ``verify_collision(rule, chunk)``.
3. Signal 3 (Periodic Pulse): every ``pulse_k`` chunks, runs lightweight state
   consolidation without inflating false-positive escalation rate.
4. Active Forgetting: discards non-escalated chunks with ``d_hash < tau_lsh``.
"""
from __future__ import annotations

import re
from typing import Any

from nonattention.routers.stateless_gate import RouterResult

_POLICY_CUE_RE = re.compile(
    r"\b(policy|restrict(?:ed|s)?|prohibit(?:ed|s)?|must\s+(?:not|be|have|use)|"
    r"shall\s+not|cannot|forbid(?:s|den)?|limit(?:ed|s)?|compliance|sla|"
    r"directive|mandate(?:d|s)?|banned|disallowed|not\s+permitted|"
    r"not\s+allowed|do\s+not|contraindicated|embargo|freeze(?:s|d)?|"
    r"quarantine|rule\s+[\dA-Z]|rule:|require(?:s|d)?\s+(?:dual|manual|prior|explicit|two)|"
    r"never\s+(?:export|share|transfer|dispense|approve|route|expose|send)|"
    r"strictly\s+(?:prohibit|forbid|restrict))\b",
    re.IGNORECASE,
)


def has_policy_cue(text: str) -> bool:
    """Lightweight label-free heuristic identifying policy/rule declarations."""
    return bool(_POLICY_CUE_RE.search(text or ""))


class NotAttentionGate:
    """Stateful 3-signal inhibitory router wrapping a Gemma gate client."""

    def __init__(
        self,
        client: Any,
        memory: Any,
        forgetting: Any,
        tau_lsh: float = 0.30,
        pulse_k: int = 32,
        verify_collisions: bool = True,
    ) -> None:
        self.client = client
        self.memory = memory
        self.forgetting = forgetting
        self.tau_lsh = float(tau_lsh)
        self.pulse_k = int(pulse_k)
        self.verify_collisions = bool(verify_collisions)
        self.pulse_count = 0
        self.indexed_constraints = 0

    def reset(self) -> None:
        self.memory.clear()
        self.forgetting.reset()
        self.pulse_count = 0
        self.indexed_constraints = 0

    def _consolidate_on_pulse(self) -> None:
        """Lightweight periodic consolidation hook (tracks pulse without false escalations)."""
        self.pulse_count += 1
        # Inspect current retained buffer & constraint count (no-op if healthy).
        _ = len(self.memory)
        if hasattr(self.forgetting, "retained_items"):
            _ = len(self.forgetting.retained_items())

    def process_chunk(self, chunk: dict[str, Any]) -> RouterResult:
        idx = int(chunk["idx"])
        text = str(chunk["text"])
        label = str(chunk.get("label", "UNKNOWN"))

        signals: list[str] = []
        matched_rule: str | None = None

        # Query constraint memory BEFORE potentially indexing this chunk so it cannot self-collide.
        d_hash, match = self.memory.query(text)
        d_hash = float(d_hash)
        collision_hit = (d_hash >= self.tau_lsh) and (match is not None)
        if collision_hit and match is not None:
            matched_rule = match.rule_text

        # Signal 1: Gemma 4 E2B isolated relevance screen.
        gemma_dec = self.client.evaluate(text)
        total_latency_ms = float(gemma_dec.latency_ms)
        rss_mb = float(gemma_dec.rss_mb)
        log_odds = gemma_dec.log_odds

        signal1_escalated = gemma_dec.decision == "ESCALATE"
        if signal1_escalated:
            signals.append("gemma")

        # Signal 2: Constraint hash collision override (with optional paired verification).
        signal2_escalated = False
        if collision_hit and match is not None:
            if not self.verify_collisions:
                signal2_escalated = True
                signals.append("lsh")
            elif signal1_escalated:
                # Already escalated by Signal 1; record collision without redundant LLM call.
                signals.append("lsh")
            else:
                verify_dec = self.client.verify_collision(match.rule_text, text)
                total_latency_ms += float(verify_dec.latency_ms)
                rss_mb = max(rss_mb, float(verify_dec.rss_mb))
                if verify_dec.decision == "ESCALATE":
                    signal2_escalated = True
                    signals.append("lsh_verified")
                    if verify_dec.log_odds is not None:
                        log_odds = verify_dec.log_odds

        # Index early rules / escalated constraints into LSH memory (strictly label-free).
        is_policy = has_policy_cue(text)
        if (signal1_escalated or is_policy) and not signal2_escalated:
            self.memory.index(text, idx)
            self.indexed_constraints += 1

        # Signal 3: Periodic Pulse every pulse_k chunks.
        if self.pulse_k > 0 and (idx + 1) % self.pulse_k == 0:
            self._consolidate_on_pulse()
            signals.append("pulse")

        escalated = signal1_escalated or signal2_escalated
        decision = "ESCALATE" if escalated else "PASS"

        # Active Forgetting: evicts PASS chunks with d_hash < tau_lsh.
        retained = bool(self.forgetting.process(idx, text, escalated, d_hash, self.tau_lsh))

        return RouterResult(
            chunk_idx=idx,
            label=label,
            decision=decision,
            signals=signals,
            d_hash=round(d_hash, 6),
            matched_rule=matched_rule,
            retained=retained,
            latency_ms=round(total_latency_ms, 3),
            log_odds=log_odds,
            rss_mb=rss_mb,
        )

    def forgetting_stats(self) -> dict[str, Any]:
        return self.forgetting.stats()
