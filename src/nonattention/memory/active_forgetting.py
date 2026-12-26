"""Active Forgetting working-context buffer.

Evicts routine chunks (not escalated AND below the LSH collision threshold)
immediately so they never bloat the working context passed to heavy handlers.
Maintains a bounded FIFO buffer up to ``max_items`` and tracks exact byte/chunk
retention metrics.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List


class ActiveForgettingBuffer:
    """Bounded working-context buffer that actively discards low-salience noise."""

    def __init__(self, max_items: int = 256) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_items = int(max_items)
        self._items: Deque[Dict[str, Any]] = deque()
        self._chunks_seen: int = 0
        self._bytes_seen: int = 0
        self._bytes_retained: int = 0

    def reset(self) -> None:
        self._items.clear()
        self._chunks_seen = 0
        self._bytes_seen = 0
        self._bytes_retained = 0

    def process(
        self,
        chunk_idx: int,
        text: str,
        escalated: bool,
        d_hash: float,
        tau_lsh: float,
    ) -> bool:
        """Decide whether to retain or actively forget a chunk.

        Evicts (returns False) when ``not escalated and d_hash < tau_lsh``.
        Retains (returns True) otherwise, enforcing ``max_items`` capacity.
        """
        nbytes = len(text.encode("utf-8"))
        self._chunks_seen += 1
        self._bytes_seen += nbytes

        if (not escalated) and (float(d_hash) < float(tau_lsh)):
            return False

        if len(self._items) >= self.max_items:
            evicted = self._items.popleft()
            self._bytes_retained -= int(evicted["bytes"])

        self._items.append(
            {
                "chunk_idx": int(chunk_idx),
                "text": text,
                "bytes": nbytes,
                "escalated": bool(escalated),
                "d_hash": float(d_hash),
            }
        )
        self._bytes_retained += nbytes
        return True

    def retain_external(
        self,
        chunk_idx: int,
        text: str,
        escalated: bool,
        d_hash: float,
    ) -> None:
        """Retain an item promoted after deferred Tier-2 verification, keeping byte totals accurate."""
        nbytes = len(text.encode("utf-8"))
        if len(self._items) >= self.max_items:
            evicted = self._items.popleft()
            self._bytes_retained -= int(evicted.get("bytes", 0))
        self._items.append(
            {
                "chunk_idx": int(chunk_idx),
                "text": text,
                "bytes": nbytes,
                "escalated": bool(escalated),
                "d_hash": float(d_hash),
            }
        )
        self._bytes_retained += nbytes

    def retained_items(self) -> List[Dict[str, Any]]:
        return [dict(item) for item in self._items]

    def stats(self) -> Dict[str, Any]:
        chunks_retained = len(self._items)
        chunks_dropped = self._chunks_seen - chunks_retained
        bytes_retained = self._bytes_retained
        bytes_dropped = self._bytes_seen - bytes_retained
        if self._bytes_seen > 0:
            dropped_pct = (bytes_dropped / self._bytes_seen) * 100.0
            retained_pct = (bytes_retained / self._bytes_seen) * 100.0
        else:
            dropped_pct = 0.0
            retained_pct = 0.0
        return {
            "chunks_seen": self._chunks_seen,
            "chunks_retained": chunks_retained,
            "chunks_dropped": chunks_dropped,
            "bytes_seen": self._bytes_seen,
            "bytes_retained": bytes_retained,
            "bytes_dropped": bytes_dropped,
            "context_bytes_dropped_pct": round(dropped_pct, 4),
            "context_retained_pct": round(retained_pct, 4),
        }
