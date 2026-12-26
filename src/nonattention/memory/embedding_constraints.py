"""Open-domain CPU embedding constraint memory and routine prototype bank.

Zero hardcoded domain lexicons or synonym tables. Uses a real local embedding
model via Ollama (``all-minilm`` by default) or a deterministic lexical-hash
``MockEmbedder`` for offline testing.

Components:
- ``OllamaEmbedder``: ``POST /api/embed`` client returning L2-normalized float32
  vectors + latency in ms, with ``ping()``, ``has_model()``, ``warmup()``,
  ``embed()``, and ``embed_batch()``.
- ``MockEmbedder``: deterministic CPU-only char/word random-projection embedder
  (zero domain lexicon) for offline unit tests and dry runs.
- ``EmbeddingConstraintTable``: fast numpy cosine lookup over stored rule
  embeddings returning ``(score, ConstraintMatch | None)``.
- ``RoutinePrototypeBank``: fixed-capacity LRU bank of EMA-updated routine
  background centroids used by Stage-0 gating to skip familiar routine chunks
  without invoking the LLM.
"""
from __future__ import annotations

import re
import time
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import httpx
import numpy as np

from nonattention.memory.lsh_constraints import _STOPWORDS, ConstraintMatch

_WORD_RE = re.compile(r"[a-z]+")


class EmbedModelNotFoundError(RuntimeError):
    """Raised when the requested Ollama embedding model is not pulled locally."""


def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        return (arr / norm).astype(np.float32, copy=False)
    return np.zeros_like(arr, dtype=np.float32)


def _l2_normalize_2d(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    out = np.where(norms > 0.0, arr / safe, 0.0)
    return out.astype(np.float32, copy=False)


def _model_matches(requested: str, installed: str) -> bool:
    req = requested.strip().lower()
    inst = installed.strip().lower()
    if req == inst:
        return True
    if ":" not in req and inst == f"{req}:latest":
        return True
    if req.endswith(":latest") and inst == req[:-7]:
        return True
    return False


class OllamaEmbedder:
    """CPU-friendly Ollama embedding client (``POST /api/embed``)."""

    def __init__(
        self,
        model: str = "all-minilm",
        host: str = "http://localhost:11434",
        timeout: float = 30.0,
        keep_alive: str = "10m",
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = float(timeout)
        self.keep_alive = keep_alive
        self._client = httpx.Client(
            base_url=self.host,
            timeout=self.timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def ping(self) -> bool:
        try:
            resp = self._client.get("/api/tags")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self) -> bool:
        try:
            resp = self._client.get("/api/tags")
            if resp.status_code != 200:
                return False
            data = resp.json()
            for item in data.get("models", []):
                name = item.get("name") or item.get("model") or ""
                if _model_matches(self.model, str(name)):
                    return True
            return False
        except (httpx.HTTPError, ValueError):
            return False

    def warmup(self) -> float:
        _, latency_ms = self.embed("warmup")
        return latency_ms

    def _raise_if_missing(self, resp: httpx.Response) -> None:
        if resp.status_code == 404:
            raise EmbedModelNotFoundError(
                f"Embedding model '{self.model}' not found on {self.host}. "
                f"Pull it with: ollama pull {self.model}"
            )
        resp.raise_for_status()

    def embed(self, text: str) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        resp = self._client.post(
            "/api/embed",
            json={
                "model": self.model,
                "input": text,
                "keep_alive": self.keep_alive,
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._raise_if_missing(resp)
        data = resp.json()
        embeddings = data.get("embeddings")
        if embeddings and len(embeddings) > 0:
            raw_vec = embeddings[0]
        elif "embedding" in data:
            raw_vec = data["embedding"]
        else:
            raise ValueError(f"Unexpected /api/embed response payload: {list(data.keys())}")
        return _l2_normalize_1d(np.asarray(raw_vec, dtype=np.float32)), latency_ms

    def embed_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, float]:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32), 0.0
        t0 = time.perf_counter()
        resp = self._client.post(
            "/api/embed",
            json={
                "model": self.model,
                "input": list(texts),
                "keep_alive": self.keep_alive,
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._raise_if_missing(resp)
        data = resp.json()
        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(texts):
            raise ValueError(
                f"Expected {len(texts)} embeddings from /api/embed, got "
                f"{0 if not embeddings else len(embeddings)}"
            )
        mat = _l2_normalize_2d(np.asarray(embeddings, dtype=np.float32))
        return mat, latency_ms


class MockEmbedder:
    """Deterministic offline embedder using pure char/word random-projection
    hashing (ZERO hardcoded domain lexicons or synonym tables)."""

    def __init__(self, dim: int = 128, seed: int = 42) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = int(dim)
        self.seed = int(seed)
        self.model = f"mock-embed-{self.dim}"

    def ping(self) -> bool:
        return True

    def has_model(self) -> bool:
        return True

    def warmup(self) -> float:
        return 0.01

    def _encode_one(self, text: str) -> np.ndarray:
        words = [w for w in _WORD_RE.findall((text or "").lower()) if len(w) >= 2 and w not in _STOPWORDS]
        if not words:
            words = _WORD_RE.findall((text or "").lower())
        if not words:
            return np.zeros(self.dim, dtype=np.float32)

        dim = self.dim
        buf = [0.0] * dim
        seed1 = self.seed & 0xFFFFFFFF
        seed2 = (self.seed + 31) & 0xFFFFFFFF
        crc32 = zlib.crc32

        def _add(feat: str, weight: float) -> None:
            raw = feat.encode("utf-8")
            h1 = crc32(raw, seed1) & 0xFFFFFFFF
            h2 = crc32(raw, seed2) & 0xFFFFFFFF
            w = weight * 0.5
            buf[h1 % dim] += w if ((h1 >> 8) & 1) else -w
            buf[(h1 >> 16) % dim] += w if ((h1 >> 24) & 1) else -w
            buf[h2 % dim] += w if ((h2 >> 8) & 1) else -w
            buf[(h2 >> 16) % dim] += w if ((h2 >> 24) & 1) else -w

        seen = set()
        for w in words:
            if w not in seen:
                seen.add(w)
                _add(f"w:{w}", 1.5)
                if len(w) >= 3:
                    for i in range(len(w) - 2):
                        _add(f"c:{w[i:i + 3]}", 0.25)
        for i in range(len(words) - 1):
            _add(f"b:{words[i]}_{words[i + 1]}", 1.0)

        return _l2_normalize_1d(np.asarray(buf, dtype=np.float32))

    def embed(self, text: str) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        vec = self._encode_one(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return vec, latency_ms

    def embed_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, float]:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32), 0.0
        t0 = time.perf_counter()
        mat = np.stack([self._encode_one(t) for t in texts], axis=0).astype(np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return mat, latency_ms


EmbedderLike = Union[OllamaEmbedder, MockEmbedder]


@dataclass
class _EmbedEntry:
    constraint_id: str
    rule_text: str
    chunk_idx: int
    vec: np.ndarray


class EmbeddingConstraintTable:
    """In-memory cosine similarity table over L2-normalized rule embeddings."""

    def __init__(self, embedder: EmbedderLike, threshold: float = 0.45) -> None:
        self.embedder = embedder
        self.threshold = float(threshold)
        self._entries: Dict[str, _EmbedEntry] = {}
        self._order: List[str] = []
        self._matrix: Optional[np.ndarray] = None
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._order.clear()
        self._matrix = None
        self._seq = 0

    def _rebuild_cache(self) -> None:
        if not self._order:
            self._matrix = None
            return
        self._matrix = np.stack([self._entries[cid].vec for cid in self._order], axis=0)

    def index(
        self,
        rule_text: str,
        chunk_idx: int,
        vec: Optional[np.ndarray] = None,
        constraint_id: Optional[str] = None,
    ) -> str:
        if vec is None:
            unit_vec, _ = self.embedder.embed(rule_text)
        else:
            unit_vec = _l2_normalize_1d(vec).copy()

        if constraint_id is None:
            constraint_id = f"emb_{chunk_idx}_{self._seq}"
            self._seq += 1
        elif constraint_id in self._entries:
            self._order.remove(constraint_id)

        self._entries[constraint_id] = _EmbedEntry(
            constraint_id=constraint_id,
            rule_text=rule_text,
            chunk_idx=int(chunk_idx),
            vec=unit_vec,
        )
        self._order.append(constraint_id)
        self._matrix = None
        return constraint_id

    def query(
        self,
        text: str,
        vec: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
    ) -> Tuple[float, Optional[ConstraintMatch]]:
        if not self._entries:
            return 0.0, None

        if vec is None:
            q_vec, _ = self.embedder.embed(text)
        else:
            q_vec = _l2_normalize_1d(vec)

        if float(np.linalg.norm(q_vec)) == 0.0:
            return 0.0, None

        if self._matrix is None:
            self._rebuild_cache()
        assert self._matrix is not None

        sims = self._matrix @ q_vec
        best_score = -1.0
        best_entry: Optional[_EmbedEntry] = None
        for idx_i, cid in enumerate(self._order):
            score = max(0.0, min(1.0, float(sims[idx_i])))
            entry = self._entries[cid]
            if score > best_score or (
                score == best_score
                and best_entry is not None
                and (entry.chunk_idx, entry.constraint_id)
                < (best_entry.chunk_idx, best_entry.constraint_id)
            ):
                best_score = score
                best_entry = entry

        if best_entry is None or best_score < 0.0:
            return 0.0, None

        thresh = self.threshold if threshold is None else float(threshold)
        if best_score >= thresh:
            return best_score, ConstraintMatch(
                constraint_id=best_entry.constraint_id,
                rule_text=best_entry.rule_text,
                score=best_score,
                chunk_idx=best_entry.chunk_idx,
            )
        return best_score, None

    def query_top_k(
        self,
        text: str,
        k: int = 1,
        vec: Optional[np.ndarray] = None,
    ) -> List[ConstraintMatch]:
        """Return top-k closest distinct rules regardless of ``self.threshold``.

        Deduplicates multiple entries sharing the same ``rule_text`` (e.g.,
        predictive violation examples), retaining each rule's highest-scoring
        entry and breaking ties by smallest ``(chunk_idx, constraint_id)``.
        """
        if not self._entries or k <= 0:
            return []

        if vec is None:
            q_vec, _ = self.embedder.embed(text)
        else:
            q_vec = _l2_normalize_1d(vec)

        if float(np.linalg.norm(q_vec)) == 0.0:
            return []

        if self._matrix is None:
            self._rebuild_cache()
        assert self._matrix is not None

        sims = self._matrix @ q_vec
        best_by_rule: Dict[str, ConstraintMatch] = {}
        for idx_i, cid in enumerate(self._order):
            score = max(0.0, min(1.0, float(sims[idx_i])))
            entry = self._entries[cid]
            cand = ConstraintMatch(
                constraint_id=entry.constraint_id,
                rule_text=entry.rule_text,
                score=score,
                chunk_idx=entry.chunk_idx,
            )
            prev = best_by_rule.get(entry.rule_text)
            if prev is None or (
                score > prev.score
                or (
                    score == prev.score
                    and (entry.chunk_idx, entry.constraint_id)
                    < (prev.chunk_idx, prev.constraint_id)
                )
            ):
                best_by_rule[entry.rule_text] = cand

        ranked = sorted(
            best_by_rule.values(),
            key=lambda m: (-m.score, m.chunk_idx, m.constraint_id),
        )
        return ranked[:k]


class RoutinePrototypeBank:
    """Fixed-capacity LRU bank of EMA-updated routine background centroids.

    Computes ``novelty(vec) = 1.0 - max_cosine(vec, prototypes)`` in ``[0, 2]``.
    Familiar recurring operational noise collapses toward novelty ``~0`` so the
    Stage-0 gate can skip calling the LLM altogether.
    """

    def __init__(self, max_prototypes: int = 16, lr: float = 0.25) -> None:
        if max_prototypes < 1:
            raise ValueError("max_prototypes must be >= 1")
        if not (0.0 < lr <= 1.0):
            raise ValueError("lr must be in (0, 1]")
        self.max_prototypes = int(max_prototypes)
        self.lr = float(lr)
        self._prototypes: List[np.ndarray] = []
        self._last_used: List[int] = []
        self._matrix: Optional[np.ndarray] = None
        self._tick: int = 0

    def __len__(self) -> int:
        return len(self._prototypes)

    def clear(self) -> None:
        self._prototypes.clear()
        self._last_used.clear()
        self._matrix = None
        self._tick = 0

    def _ensure_matrix(self) -> np.ndarray:
        if self._matrix is None:
            self._matrix = np.stack(self._prototypes, axis=0)
        return self._matrix

    def novelty(self, vec: np.ndarray) -> float:
        if not self._prototypes:
            return 1.0
        q = _l2_normalize_1d(vec)
        if float(np.linalg.norm(q)) == 0.0:
            return 1.0
        sims = self._ensure_matrix() @ q
        max_cos = float(np.max(sims))
        return float(np.clip(1.0 - max_cos, 0.0, 2.0))

    def update(self, vec: np.ndarray, merge_novelty_threshold: float = 0.20) -> None:
        q = _l2_normalize_1d(vec)
        if float(np.linalg.norm(q)) == 0.0:
            return
        self._tick += 1

        if self._prototypes:
            sims = self._ensure_matrix() @ q
            best_idx = int(np.argmax(sims))
            best_novelty = float(np.clip(1.0 - float(sims[best_idx]), 0.0, 2.0))
            if best_novelty <= float(merge_novelty_threshold):
                merged = (1.0 - self.lr) * self._prototypes[best_idx] + self.lr * q
                self._prototypes[best_idx] = _l2_normalize_1d(merged)
                self._last_used[best_idx] = self._tick
                self._matrix = None
                return

        if len(self._prototypes) < self.max_prototypes:
            self._prototypes.append(q.copy())
            self._last_used.append(self._tick)
        else:
            lru_idx = int(np.argmin(self._last_used))
            self._prototypes[lru_idx] = q.copy()
            self._last_used[lru_idx] = self._tick
        self._matrix = None
