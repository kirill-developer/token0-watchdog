"""Week 1 Stateless Relevance Gate router."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RouterResult:
    """Per-chunk routing outcome shared by StatelessGate, NotAttentionGate, and Stage0NotAttentionGate."""

    chunk_idx: int
    label: str
    decision: str  # "PASS" or "ESCALATE"
    signals: list[str] = field(default_factory=list)
    d_hash: float = 0.0
    matched_rule: str | None = None
    retained: bool = False
    latency_ms: float = 0.0
    log_odds: float | None = None
    rss_mb: float = 0.0
    llm_called: bool = True
    novelty: float | None = None
    embed_ms: float = 0.0
    audit_reason: str | None = None
    tier: str = "tier1"


class StatelessGate:
    """Baseline router: evaluates each chunk independently with no cross-chunk state."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self._chunks_seen = 0
        self._chunks_retained = 0
        self._bytes_seen = 0
        self._bytes_retained = 0

    def reset(self) -> None:
        self._chunks_seen = 0
        self._chunks_retained = 0
        self._bytes_seen = 0
        self._bytes_retained = 0

    def process_chunk(self, chunk: dict[str, Any]) -> RouterResult:
        idx = int(chunk["idx"])
        text = str(chunk["text"])
        label = str(chunk.get("label", "UNKNOWN"))

        dec = self.client.evaluate(text)
        escalated = dec.decision == "ESCALATE"
        signals = ["gemma"] if escalated else []

        n_bytes = len(text.encode("utf-8"))
        self._chunks_seen += 1
        self._bytes_seen += n_bytes
        if escalated:
            self._chunks_retained += 1
            self._bytes_retained += n_bytes

        return RouterResult(
            chunk_idx=idx,
            label=label,
            decision=dec.decision,
            signals=signals,
            d_hash=0.0,
            matched_rule=None,
            retained=escalated,
            latency_ms=round(dec.latency_ms, 3),
            log_odds=dec.log_odds,
            rss_mb=dec.rss_mb,
        )

    def forgetting_stats(self) -> dict[str, Any]:
        bytes_dropped = self._bytes_seen - self._bytes_retained
        dropped_pct = (bytes_dropped / self._bytes_seen * 100.0) if self._bytes_seen else 0.0
        retained_pct = (self._bytes_retained / self._bytes_seen * 100.0) if self._bytes_seen else 0.0
        return {
            "chunks_seen": self._chunks_seen,
            "chunks_retained": self._chunks_retained,
            "chunks_dropped": self._chunks_seen - self._chunks_retained,
            "bytes_seen": self._bytes_seen,
            "bytes_retained": self._bytes_retained,
            "bytes_dropped": bytes_dropped,
            "context_bytes_dropped_pct": round(dropped_pct, 2),
            "context_retained_pct": round(retained_pct, 2),
        }
