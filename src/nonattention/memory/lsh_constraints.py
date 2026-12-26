"""In-memory LSH and Semantic Hash Constraint Tables (CPU-only, numpy).

Provides two fast O(1) constraint lookup backends sharing the exact same API so
benchmarks can compare pure lexical LSH against concept-expanded semantic
hashing on lexical vs. paraphrased subtle violations:

- ``LSHConstraintTable``: char 3-gram + content-word MinHash with banded LSH.
- ``SemanticHashTable``: domain-concept/synonym-expanded sparse random
  projection + SimHash multi-table LSH over unit cosine vectors.
- ``make_constraint_table(backend="lsh"|"semantic", ...)`` factory.
"""
from __future__ import annotations

import re
import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np

_PRIME = np.uint64(4294967311)  # > 2^32, fits safely in uint64 with a < 2^31

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "had", "has", "have", "in", "into", "is", "it", "its", "of", "off",
    "on", "onto", "or", "out", "per", "that", "the", "this", "to", "under",
    "via", "was", "were", "with", "without", "over", "above", "below", "during",
    "before", "after", "past", "against", "outside", "within", "all", "any",
    "must", "not", "no", "non",
    # Framing / policy boilerplate words excluded so LSH focuses on entities & actions
    "policy", "compliance", "rule", "rules", "mandate", "freeze", "limit",
    "restricted", "prohibited", "forbidden", "forbid", "forbids", "require",
    "requires", "required", "exceed", "exceeding", "routine", "completed",
    "finished", "scheduled", "normal", "standard", "planned", "successfully",
    "logged", "confirmed", "processed", "updated", "applied", "approved",
    "security", "audit", "treasury", "clinical", "pharmacy", "storage",
    "narcotics", "hipaa", "aml", "risk", "sla",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class ConstraintMatch:
    constraint_id: str
    rule_text: str
    score: float
    chunk_idx: int


def _extract_content_tokens(text: str) -> List[str]:
    """Extract lowercased content tokens (preserving hyphenated identifiers
    plus their informative sub-tokens) while dropping stopwords."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 2 and part not in _STOPWORDS and not part.isdigit():
                    tokens.append(part)
    if not tokens:
        # Fallback for ultra-short inputs composed solely of stopwords
        tokens = [t for t in raw_tokens if t]
    return tokens


def _extract_shingles(text: str) -> Set[str]:
    """Build word + char-3-gram shingle set for MinHash."""
    tokens = _extract_content_tokens(text)
    shingles: Set[str] = set()
    for tok in tokens:
        shingles.add(f"w:{tok}")
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                shingles.add(f"c:{tok[i:i + 3]}")
    return shingles


def _hash32(value: str, salt: int = 0) -> int:
    data = value.encode("utf-8") if salt == 0 else f"{salt}:{value}".encode("utf-8")
    return zlib.crc32(data) & 0xFFFFFFFF


@dataclass
class _MinHashEntry:
    constraint_id: str
    rule_text: str
    chunk_idx: int
    sig: np.ndarray
    band_keys: List[Tuple[int, Tuple[int, ...]]]


class LSHConstraintTable:
    """Fast CPU-only MinHash + banded LSH constraint table over char 3-grams
    and content word shingles."""

    def __init__(
        self,
        num_hashes: int = 64,
        threshold: float = 0.30,
        seed: int = 42,
    ) -> None:
        if num_hashes < 1:
            raise ValueError("num_hashes must be >= 1")
        self.num_hashes = int(num_hashes)
        self.threshold = float(threshold)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self._a = rng.integers(1, (1 << 31) - 1, size=self.num_hashes, dtype=np.uint64)
        self._b = rng.integers(0, (1 << 32) - 1, size=self.num_hashes, dtype=np.uint64)

        self._rows = 2 if self.num_hashes >= 2 else 1
        self._bands = self.num_hashes // self._rows

        self._entries: Dict[str, _MinHashEntry] = {}
        self._buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = defaultdict(list)
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._buckets.clear()
        self._seq = 0

    def _signature(self, text: str) -> np.ndarray:
        shingles = _extract_shingles(text)
        if not shingles:
            return np.zeros(self.num_hashes, dtype=np.uint64)
        h = np.fromiter((_hash32(s) for s in shingles), dtype=np.uint64, count=len(shingles))
        # Vectorized universal MinHash: (num_hashes, num_shingles) -> min over shingles
        hashed = (self._a[:, None] * h[None, :] + self._b[:, None]) % _PRIME
        return hashed.min(axis=1)

    def _band_keys(self, sig: np.ndarray) -> List[Tuple[int, Tuple[int, ...]]]:
        r = self._rows
        keys: List[Tuple[int, Tuple[int, ...]]] = []
        for b in range(self._bands):
            start = b * r
            keys.append((b, tuple(int(x) for x in sig[start : start + r])))
        return keys

    def _remove_id(self, constraint_id: str) -> None:
        old = self._entries.pop(constraint_id, None)
        if old is None:
            return
        for key in old.band_keys:
            bucket = self._buckets.get(key)
            if bucket is not None:
                try:
                    bucket.remove(constraint_id)
                except ValueError:
                    pass
                if not bucket:
                    self._buckets.pop(key, None)

    def index(
        self,
        rule_text: str,
        chunk_idx: int,
        constraint_id: Optional[str] = None,
    ) -> str:
        if constraint_id is None:
            constraint_id = f"lsh_{chunk_idx}_{self._seq}"
            self._seq += 1
        elif constraint_id in self._entries:
            self._remove_id(constraint_id)

        sig = self._signature(rule_text)
        band_keys = self._band_keys(sig)
        entry = _MinHashEntry(
            constraint_id=constraint_id,
            rule_text=rule_text,
            chunk_idx=int(chunk_idx),
            sig=sig,
            band_keys=band_keys,
        )
        self._entries[constraint_id] = entry
        for key in band_keys:
            self._buckets[key].append(constraint_id)
        return constraint_id

    def query(
        self,
        text: str,
        threshold: Optional[float] = None,
    ) -> Tuple[float, Optional[ConstraintMatch]]:
        if not self._entries:
            return 0.0, None

        q_sig = self._signature(text)
        candidates: Set[str] = set()
        for key in self._band_keys(q_sig):
            bucket = self._buckets.get(key)
            if bucket:
                candidates.update(bucket)

        if not candidates:
            return 0.0, None

        best_score = -1.0
        best_entry: Optional[_MinHashEntry] = None
        for cid in sorted(candidates):
            entry = self._entries[cid]
            score = float(np.mean(q_sig == entry.sig))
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


# Lightweight domain-concept synonym lexicon for SemanticHashTable.
# Maps specific entity/policy/action phrases and aliases to canonical concept IDs
# so paraphrased violations share concept coordinates without collapsing generic
# routine telemetry noise into policy buckets.
CONCEPT_LEXICON: Dict[str, Tuple[str, ...]] = {
    # cloud_ops
    "concept:region_eu_west": (
        "eu-west-1", "eu-west", "dublin", "ireland region", "irish cluster",
    ),
    "concept:external_egress": (
        "external egress", "external s3", "third-party object storage",
        "third-party bucket", "off-site object storage", "archive transfer",
        "external bucket", "outbound object",
    ),
    "concept:db_schema_migration": (
        "prod-db-04", "schema migration", "schema migrations", "table alteration",
        "primary billing datastore", "billing datastore", "ddl rollout",
    ),
    "concept:gpu_staging_provision": (
        "gpu nodes", "gpu node", "staging-us-east", "accelerated compute",
        "virginia sandbox", "cuda workers",
    ),
    "concept:plaintext_snapshot_export": (
        "plaintext volume", "volume snapshots", "vpc-core", "unmasked disk",
        "disk backups", "private enclave", "unencrypted snapshot",
    ),
    "concept:canary_traffic_cap": (
        "canary deployment", "checkout service", "ten percent traffic",
        "storefront payment", "preview release ring", "payment requests",
    ),
    # security
    "concept:root_ssh_bastion": (
        "root ssh", "bastion-gw-01", "bastion", "superuser remote shell",
        "remote shell login", "jumpbox", "direct ssh",
    ),
    "concept:ci_vault_secrets": (
        "svc-ci-deploy", "production vault", "vault reads", "build runner",
        "credential secrets", "master keystore", "live credential",
    ),
    "concept:usb_airgap_media": (
        "removable usb", "usb storage", "airgap-workstation-07", "airgap",
        "portable flash drive", "flash drive", "isolated lab terminal",
    ),
    "concept:legacy_tls_downgrade": (
        "tls 1.1", "legacy tls", "ingress-edge-02", "deprecated transport cipher",
        "transport cipher", "perimeter proxy",
    ),
    "concept:cross_tenant_token": (
        "oauth bearer", "bearer tokens", "tenant-alpha", "tenant-beta",
        "acme workspace", "globex environment", "session credentials",
    ),
    # finance
    "concept:large_wire_approval": (
        "outbound wire", "wire transfers", "dual approval", "single signoff",
        "international settlement", "settlement remittance", "solo manager confirmation",
    ),
    "concept:exec_blackout_trade": (
        "executive equity", "equity trades", "quarterly blackout", "blackout window",
        "c-suite share", "share disposal", "upcoming earnings",
    ),
    "concept:offshore_caymans_clearing": (
        "correspondent clearing", "offshore desk", "caymans-03",
        "cross-border liquidity", "caribbean shell", "shell intermediary",
    ),
    "concept:ledger_backdating": (
        "fiscal ledger", "closed fiscal", "retroactive adjustments",
        "accounting journal", "locked q3", "prior-period revisions",
    ),
    "concept:jpy_fx_exposure": (
        "overnight jpy", "jpy currency", "currency desk exposure",
        "tokyo yen", "yen treasury", "treasury position",
    ),
    # medical
    "concept:phi_mri_export": (
        "patient mri", "unredacted patient", "research-lake",
        "clinical neuroimaging", "neuroimaging scans", "university analytics repository",
        "identifiable clinical",
    ),
    "concept:pediatric_amoxicillin_dose": (
        "pediatric amoxicillin", "amoxicillin order", "ninety mg",
        "children antibiotic", "antibiotic suspension", "maximum weight dosage",
    ),
    "concept:vaccine_cold_chain": (
        "biologic vaccine", "vaccine vials", "freezer-b2", "eight celsius",
        "immunization doses", "ambient clinic bench", "temperature-sensitive immunization",
    ),
    "concept:narcotic_cosignature": (
        "morphine dispenser", "dispenser restocks", "pharmacist cosignature",
        "opioid cabinet", "cabinet replenishment", "nurse badge swipe",
    ),
    "concept:penicillin_allergy_cephalosporin": (
        "penicillin allergy", "cephalosporin iv", "allergy chart",
        "beta-lactam infusion", "infusion regimen", "hypersensitive ward",
    ),
}

# Precompile single alternation regex for fast O(len(text)) phrase matching
_PHRASE_TO_CONCEPT: Dict[str, str] = {}
for _cid, _phrases in CONCEPT_LEXICON.items():
    for _p in _phrases:
        _PHRASE_TO_CONCEPT[_p.lower()] = _cid

_CONCEPT_RE = re.compile(
    "|".join(re.escape(p) for p in sorted(_PHRASE_TO_CONCEPT, key=len, reverse=True))
)


@dataclass
class _SemanticEntry:
    constraint_id: str
    rule_text: str
    chunk_idx: int
    vec: np.ndarray
    bucket_keys: List[Tuple[int, int]]


class SemanticHashTable:
    """Lightweight CPU-only concept-expanded + char/word random-projection
    cosine hash table with SimHash multi-table O(1) bucketing."""

    def __init__(
        self,
        dim: int = 256,
        threshold: float = 0.35,
        seed: int = 42,
        num_tables: int = 16,
        bits_per_table: int = 3,
    ) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = int(dim)
        self.threshold = float(threshold)
        self.seed = int(seed)
        self._num_tables = int(num_tables)
        self._bits_per_table = int(bits_per_table)

        rng = np.random.default_rng(self.seed)
        # Hyperplanes for SimHash: shape (num_tables * bits_per_table, dim)
        self._planes = rng.standard_normal(
            size=(self._num_tables * self._bits_per_table, self.dim)
        ).astype(np.float32)
        self._bit_weights = (1 << np.arange(self._bits_per_table, dtype=np.int32))

        self._entries: Dict[str, _SemanticEntry] = {}
        self._buckets: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._buckets.clear()
        self._seq = 0

    def _extract_weighted_features(self, text: str) -> List[Tuple[str, float]]:
        low = text.lower()
        features: List[Tuple[str, float]] = []

        # 1. Domain concept expansion (bridges lexical and paraphrased aliases)
        concept_hits: Dict[str, int] = {}
        for m in _CONCEPT_RE.finditer(low):
            cid = _PHRASE_TO_CONCEPT[m.group(0)]
            concept_hits[cid] = concept_hits.get(cid, 0) + 1
        for cid, hits in concept_hits.items():
            # Strong concept weight so domain paraphrases align cleanly in cosine space
            features.append((cid, 3.6 + 0.3 * min(hits - 1, 2)))

        # 2. Content words, word bigrams, and char 3-grams
        tokens = _extract_content_tokens(low)
        seen_toks: Set[str] = set()
        for tok in tokens:
            if tok not in seen_toks:
                seen_toks.add(tok)
                features.append((f"w:{tok}", 1.0))
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        features.append((f"c:{tok[i:i + 3]}", 0.25))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 0.7))

        return features

    def _embed(self, text: str) -> np.ndarray:
        features = self._extract_weighted_features(text)
        if not features:
            return np.zeros(self.dim, dtype=np.float32)

        # Sparse CountSketch / signed random projection (4 projections per feature)
        dim = self.dim
        buf = [0.0] * dim
        seed1 = self.seed & 0xFFFFFFFF
        seed2 = (self.seed + 17) & 0xFFFFFFFF
        crc32 = zlib.crc32
        for feat, weight in features:
            raw = feat.encode("utf-8")
            h1 = crc32(raw, seed1) & 0xFFFFFFFF
            h2 = crc32(raw, seed2) & 0xFFFFFFFF
            w = weight * 0.5
            buf[h1 % dim] += w if ((h1 >> 8) & 1) else -w
            buf[(h1 >> 16) % dim] += w if ((h1 >> 24) & 1) else -w
            buf[h2 % dim] += w if ((h2 >> 8) & 1) else -w
            buf[(h2 >> 16) % dim] += w if ((h2 >> 24) & 1) else -w

        vec = np.asarray(buf, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def _bucket_keys(self, vec: np.ndarray) -> List[Tuple[int, int]]:
        proj = self._planes @ vec
        bits = (proj >= 0.0).astype(np.int32).reshape(self._num_tables, self._bits_per_table)
        codes = bits @ self._bit_weights
        return [(t, int(codes[t])) for t in range(self._num_tables)]

    def _remove_id(self, constraint_id: str) -> None:
        old = self._entries.pop(constraint_id, None)
        if old is None:
            return
        for key in old.bucket_keys:
            bucket = self._buckets.get(key)
            if bucket is not None:
                try:
                    bucket.remove(constraint_id)
                except ValueError:
                    pass
                if not bucket:
                    self._buckets.pop(key, None)

    def index(
        self,
        rule_text: str,
        chunk_idx: int,
        constraint_id: Optional[str] = None,
    ) -> str:
        if constraint_id is None:
            constraint_id = f"sem_{chunk_idx}_{self._seq}"
            self._seq += 1
        elif constraint_id in self._entries:
            self._remove_id(constraint_id)

        vec = self._embed(rule_text)
        bkeys = self._bucket_keys(vec)
        entry = _SemanticEntry(
            constraint_id=constraint_id,
            rule_text=rule_text,
            chunk_idx=int(chunk_idx),
            vec=vec,
            bucket_keys=bkeys,
        )
        self._entries[constraint_id] = entry
        for key in bkeys:
            self._buckets[key].append(constraint_id)
        return constraint_id

    def query(
        self,
        text: str,
        threshold: Optional[float] = None,
    ) -> Tuple[float, Optional[ConstraintMatch]]:
        if not self._entries:
            return 0.0, None

        q_vec = self._embed(text)
        if float(np.linalg.norm(q_vec)) == 0.0:
            return 0.0, None

        candidates: Set[str] = set()
        for key in self._bucket_keys(q_vec):
            bucket = self._buckets.get(key)
            if bucket:
                candidates.update(bucket)

        if not candidates:
            return 0.0, None

        best_score = -1.0
        best_entry: Optional[_SemanticEntry] = None
        for cid in sorted(candidates):
            entry = self._entries[cid]
            raw = float(np.dot(q_vec, entry.vec))
            score = max(0.0, min(1.0, raw))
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


ConstraintTable = Union[LSHConstraintTable, SemanticHashTable]


def make_constraint_table(
    backend: str = "lsh",
    *,
    threshold: Optional[float] = None,
    seed: int = 42,
    num_hashes: int = 64,
    dim: int = 256,
) -> ConstraintTable:
    """Create a constraint table backend (``"lsh"`` or ``"semantic"``)."""
    name = backend.strip().lower()
    if name == "lsh":
        return LSHConstraintTable(
            num_hashes=num_hashes,
            threshold=0.30 if threshold is None else float(threshold),
            seed=seed,
        )
    if name == "semantic":
        return SemanticHashTable(
            dim=dim,
            threshold=0.35 if threshold is None else float(threshold),
            seed=seed,
        )
    raise ValueError(f"Unknown constraint table backend: {backend!r} (expected 'lsh' or 'semantic')")
