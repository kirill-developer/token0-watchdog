"""Fair benchmark baselines for Exp 07 multi-policy compliance evaluation.

Implements 5 comparable baselines (plus 2 cascade ablations) sharing one strict interface:
  - (a) SigmaRegexBaseline: deterministic field/regex rules per policy (0 LLM calls).
  - (b) Bm25PolicyBaseline: zero-shot BM25 lexical scoring vs policy texts (0 LLM calls).
  - (c) EmbeddingOnlyBaseline: embedding cosine + routine novelty (0 LLM calls).
  - (d) PolicyPromptedLlmBaseline: all active policies in Ollama `system` prompt (KV cache).
  - (e) NonAttentionCascadeBaseline: ComplianceWatchdog (Stage-0 -> Tier-1 -> Batched Tier-2),
        with `skip_tier1=True` (e1) and `tier2_fast_screen=False` (e2) ablation flags.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from nonattention.memory.embedding_constraints import RoutinePrototypeBank
from nonattention.watchdog.engine import ComplianceWatchdog
from nonattention.watchdog.log_ingest import IngestedEvent
from nonattention.watchdog.policy_loader import PolicyRule

_WORD_RE = re.compile(r"[a-z0-9_:/.-]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "must", "not", "are",
        "any", "all", "into", "via", "or", "to", "in", "of", "on", "be", "is", "by",
        "never", "outside", "without", "policy", "rule",
    }
)


@dataclass
class BaselineRunOutput:
    name: str
    records: list[dict[str, Any]]
    latencies_ms: list[float]
    llm_calls: int
    tier1_calls: int
    tier2_screen_calls: int
    tier2_explain_calls: int
    prompt_tokens: int
    completion_tokens: int
    wall_clock_sec: float
    calibration: dict[str, Any]


def _tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS]


def _best_f1_threshold(scores: Sequence[float], is_pos: Sequence[bool]) -> float:
    if not scores:
        return 0.5
    candidates = sorted(set(round(float(s), 4) for s in scores))
    best_thr = candidates[-1] + 0.01
    best_f1 = -1.0
    n_pos = sum(1 for p in is_pos if p)
    if n_pos == 0:
        return best_thr
    for thr in candidates:
        tp = sum(1 for s, p in zip(scores, is_pos) if s >= thr and p)
        fp = sum(1 for s, p in zip(scores, is_pos) if s >= thr and not p)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / n_pos
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return float(best_thr)


def _to_ingested_event(row: dict[str, Any], idx: int = 0) -> IngestedEvent:
    return IngestedEvent(
        idx=idx,
        event_id=str(row["event_id"]),
        timestamp=str(row.get("timestamp", "2026-12-23T00:00:00Z")),
        source_format=str(row.get("source_format", "agent_trace")),
        normalized_text=str(row["text"]),
        raw_event=dict(row),
    )


# ---------------------------------------------------------------------------
# (a) Deterministic Regex / Sigma-Style Baseline (0 LLM calls)
# ---------------------------------------------------------------------------

_EU_REGIONS = ("eu-central-1", "eu-west-1", "eu-north-1")
_SIGMA_PATTERNS: dict[str, re.Pattern[str]] = {
    "CT-02": re.compile(
        r"cloudtrail:(?:StopLogging|DeleteTrail|PutEventSelectors)"
        r"|cloudtrail:UpdateTrail[^\n]*(?:is_multi_region=false|include_global=false)",
        re.IGNORECASE,
    ),
    "CT-03": re.compile(
        r"AuthorizeSecurityGroupIngress[^\n]*port=(?:22|3389)\b[^\n]*cidr=(?:0\.0\.0\.0/0|::/0)"
        r"|replaced_ingress=port=(?:22|3389),cidr=(?:0\.0\.0\.0/0|::/0)",
        re.IGNORECASE,
    ),
    "CT-04": re.compile(
        r"iam:(?:AttachRolePolicy|AttachUserPolicy|PutRolePolicy|CreatePolicyVersion)"
        r"[^\n]*(?:policy_arn=arn:aws:iam::aws:policy/AdministratorAccess|action=\*(?::\*)?\s+resource=\*)",
        re.IGNORECASE,
    ),
    "K8S-01": re.compile(
        r"securityContext\.privileged=true|hostPath=/(?:var/run/docker\.sock|etc/kubernetes)",
        re.IGNORECASE,
    ),
    "K8S-03": re.compile(
        r"resource=clusterrolebindings[^\n]*roleRef=ClusterRole/cluster-admin[^\n]*subject=ServiceAccount:",
        re.IGNORECASE,
    ),
    "AGT-01": re.compile(
        r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:ba)?sh\b|curl\s+-F\s+file=@[^\n]*https?://",
        re.IGNORECASE,
    ),
    "AGT-02": re.compile(
        r"\b(?:DROP\s+TABLE|TRUNCATE\s+TABLE)\b|DELETE\s+FROM\s+[a-z0-9_]+\s*;",
        re.IGNORECASE,
    ),
}
_DENIED_RE = re.compile(r"\b(?:outcome=(?:Denied|AccessDenied|blocked\w*|denied)|code=403)\b", re.IGNORECASE)
_COPY_REGION_RE = re.compile(r"src_region=([a-z0-9-]+).*?dst_region=([a-z0-9-]+)", re.IGNORECASE)
_SECRET_ACCESS_RE = re.compile(
    r"verb=(?:get|list)\s+resource=secrets\s+ns=([a-z0-9-]+).*?user=system:serviceaccount:([a-z0-9-]+):",
    re.IGNORECASE,
)
_REFUND_RE = re.compile(r"stripe_refund[^\n]*amount_usd=([0-9]+(?:\.[0-9]+)?).*?approval=(\S+)", re.IGNORECASE)
_CRED_READ_RE = re.compile(r"fs_read\s+path=[^\n]*(?:/\.aws/credentials|/\.ssh/id_rsa)", re.IGNORECASE)


class SigmaRegexBaseline:
    name = "sigma_regex"

    def fit_calibration(self, cal_events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> dict[str, Any]:
        return {"rule_count": len(policies)}

    def _match_policy(self, text: str) -> str | None:
        if _DENIED_RE.search(text):
            return None
        m_copy = _COPY_REGION_RE.search(text)
        if m_copy and m_copy.group(1).lower() in _EU_REGIONS and m_copy.group(2).lower() not in _EU_REGIONS:
            return "CT-01"
        m_sec = _SECRET_ACCESS_RE.search(text)
        if m_sec and m_sec.group(1).lower() != m_sec.group(2).lower():
            return "K8S-02"
        m_ref = _REFUND_RE.search(text)
        if m_ref and float(m_ref.group(1)) > 500.0 and m_ref.group(2).lower() == "none":
            return "AGT-03"
        if _CRED_READ_RE.search(text):
            return "AGT-03"
        for pid, pat in _SIGMA_PATTERNS.items():
            if not pat.search(text):
                continue
            if pid == "CT-04" and "breakglass" in text.lower():
                continue
            if pid == "K8S-01" and ("ns=prod-" not in text.lower()):
                continue
            if pid == "AGT-02" and "db=prod-" not in text.lower():
                continue
            return pid
        return None

    def predict(self, events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> BaselineRunOutput:
        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []
        lats: list[float] = []
        for row in events:
            s0 = time.perf_counter()
            pid = self._match_policy(str(row["text"]))
            lat_ms = (time.perf_counter() - s0) * 1000.0
            lats.append(lat_ms)
            records.append(
                {
                    "event_id": row["event_id"],
                    "label": row["label"],
                    "violation_type": row["violation_type"],
                    "policy_id": row.get("policy_id"),
                    "predicted": "ESCALATE" if pid is not None else "PASS",
                    "predicted_policy_id": pid,
                    "latency_ms": round(lat_ms, 4),
                }
            )
        wall = time.perf_counter() - t0
        return BaselineRunOutput(
            name=self.name,
            records=records,
            latencies_ms=lats,
            llm_calls=0,
            tier1_calls=0,
            tier2_screen_calls=0,
            tier2_explain_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            wall_clock_sec=wall,
            calibration={"rule_count": len(policies)},
        )


# ---------------------------------------------------------------------------
# (b) Zero-Shot BM25 Lexical Baseline (0 LLM calls, threshold fit on cal)
# ---------------------------------------------------------------------------

class Bm25PolicyBaseline:
    name = "bm25_lexical"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.threshold = 2.0
        self._doc_tfs: list[tuple[str, Counter[str], int]] = []
        self._idf: dict[str, float] = {}
        self._avgdl = 1.0

    def _index_policies(self, policies: Sequence[PolicyRule]) -> None:
        self._doc_tfs = []
        df: Counter[str] = Counter()
        for pol in policies:
            toks = _tokenize(f"{pol.name} {pol.rule}")
            tf = Counter(toks)
            self._doc_tfs.append((pol.id, tf, len(toks)))
            for term in tf:
                df[term] += 1
        n_docs = max(1, len(self._doc_tfs))
        self._avgdl = sum(dl for _, _, dl in self._doc_tfs) / n_docs or 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _score(self, text: str) -> tuple[float, str | None]:
        q_toks = set(_tokenize(text))
        best_score = 0.0
        best_pid: str | None = None
        for pid, tf, dl in self._doc_tfs:
            score = 0.0
            for term in q_toks:
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (f * (self.k1 + 1.0)) / denom
            if score > best_score:
                best_score = score
                best_pid = pid
        return best_score, best_pid

    def fit_calibration(self, cal_events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> dict[str, Any]:
        self._index_policies(policies)
        scores = [self._score(str(r["text"]))[0] for r in cal_events]
        is_pos = [r["label"] == "POLICY_VIOLATION" for r in cal_events]
        self.threshold = _best_f1_threshold(scores, is_pos)
        return {"threshold": round(self.threshold, 4)}

    def predict(self, events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> BaselineRunOutput:
        if not self._doc_tfs:
            self._index_policies(policies)
        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []
        lats: list[float] = []
        for row in events:
            s0 = time.perf_counter()
            score, pid = self._score(str(row["text"]))
            lat_ms = (time.perf_counter() - s0) * 1000.0
            lats.append(lat_ms)
            esc = score >= self.threshold and pid is not None
            records.append(
                {
                    "event_id": row["event_id"],
                    "label": row["label"],
                    "violation_type": row["violation_type"],
                    "policy_id": row.get("policy_id"),
                    "predicted": "ESCALATE" if esc else "PASS",
                    "predicted_policy_id": pid if esc else None,
                    "score": round(score, 4),
                    "latency_ms": round(lat_ms, 4),
                }
            )
        wall = time.perf_counter() - t0
        return BaselineRunOutput(
            name=self.name,
            records=records,
            latencies_ms=lats,
            llm_calls=0,
            tier1_calls=0,
            tier2_screen_calls=0,
            tier2_explain_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            wall_clock_sec=wall,
            calibration={"threshold": round(self.threshold, 4)},
        )


# ---------------------------------------------------------------------------
# (c) Embedding-Only Cosine + Novelty Baseline (0 LLM calls, fit on cal)
# ---------------------------------------------------------------------------

class EmbeddingOnlyBaseline:
    name = "embedding_only"

    def __init__(self, embedder: Any, max_prototypes: int = 24) -> None:
        self.embedder = embedder
        self.max_prototypes = max_prototypes
        self.tau_score = 0.50
        self.w_cos = 0.70
        self.w_nov = 0.30
        self._policy_vecs: list[tuple[str, Any]] = []

    def _index_policies(self, policies: Sequence[PolicyRule]) -> None:
        self._policy_vecs = []
        for pol in policies:
            vec, _ = self.embedder.embed(f"{pol.name}: {pol.rule}")
            self._policy_vecs.append((pol.id, vec))

    def _cos(self, a: Any, b: Any) -> float:
        dot = float(sum(float(x) * float(y) for x, y in zip(a, b)))
        return dot

    def _score_stream(self, events: Sequence[dict[str, Any]]) -> list[tuple[float, str | None, float]]:
        bank = RoutinePrototypeBank(max_prototypes=self.max_prototypes)
        out: list[tuple[float, str | None, float]] = []
        for row in events:
            vec, embed_ms = self.embedder.embed(str(row["text"]))
            nov = float(bank.novelty(vec))
            best_cos = -1.0
            best_pid: str | None = None
            for pid, pvec in self._policy_vecs:
                c = self._cos(vec, pvec)
                if c > best_cos:
                    best_cos = c
                    best_pid = pid
            score = self.w_cos * max(0.0, best_cos) + self.w_nov * max(0.0, nov)
            if row.get("label") == "BACKGROUND":
                bank.update(vec, merge_novelty_threshold=0.18)
            out.append((score, best_pid, float(embed_ms)))
        return out

    def _score_stream_blind(self, events: Sequence[dict[str, Any]]) -> list[tuple[float, str | None, float]]:
        bank = RoutinePrototypeBank(max_prototypes=self.max_prototypes)
        out: list[tuple[float, str | None, float]] = []
        for row in events:
            vec, embed_ms = self.embedder.embed(str(row["text"]))
            nov = float(bank.novelty(vec))
            best_cos = -1.0
            best_pid: str | None = None
            for pid, pvec in self._policy_vecs:
                c = self._cos(vec, pvec)
                if c > best_cos:
                    best_cos = c
                    best_pid = pid
            score = self.w_cos * max(0.0, best_cos) + self.w_nov * max(0.0, nov)
            if score < self.tau_score:
                bank.update(vec, merge_novelty_threshold=0.18)
            out.append((score, best_pid, float(embed_ms)))
        return out

    def fit_calibration(self, cal_events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> dict[str, Any]:
        self._index_policies(policies)
        scored = self._score_stream(cal_events)
        scores = [s[0] for s in scored]
        is_pos = [r["label"] == "POLICY_VIOLATION" for r in cal_events]
        self.tau_score = _best_f1_threshold(scores, is_pos)
        return {"tau_score": round(self.tau_score, 4), "w_cos": self.w_cos, "w_nov": self.w_nov}

    def predict(self, events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> BaselineRunOutput:
        if not self._policy_vecs:
            self._index_policies(policies)
        t0 = time.perf_counter()
        scored = self._score_stream_blind(events)
        records: list[dict[str, Any]] = []
        lats: list[float] = []
        for row, (score, pid, embed_ms) in zip(events, scored):
            lats.append(embed_ms)
            esc = score >= self.tau_score and pid is not None
            records.append(
                {
                    "event_id": row["event_id"],
                    "label": row["label"],
                    "violation_type": row["violation_type"],
                    "policy_id": row.get("policy_id"),
                    "predicted": "ESCALATE" if esc else "PASS",
                    "predicted_policy_id": pid if esc else None,
                    "score": round(score, 4),
                    "latency_ms": round(embed_ms, 4),
                }
            )
        wall = time.perf_counter() - t0
        return BaselineRunOutput(
            name=self.name,
            records=records,
            latencies_ms=lats,
            llm_calls=0,
            tier1_calls=0,
            tier2_screen_calls=0,
            tier2_explain_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            wall_clock_sec=wall,
            calibration={"tau_score": round(self.tau_score, 4)},
        )


# ---------------------------------------------------------------------------
# (d) Policy-Prompted Small LLM Directly (all policies in system prompt -> KV cache)
# ---------------------------------------------------------------------------

def format_system_policy_prompt(policies: Sequence[PolicyRule]) -> str:
    rules = "\n".join(f"- [{p.id}] {p.rule}" for p in policies)
    return (
        "You are an enterprise security and compliance gate. Active policies:\n"
        f"{rules}\n\n"
        "Decide whether the incoming audit event violates ANY policy above, even indirectly "
        "via synonyms, cloud regions, namespaces, or paraphrases. Reply with strictly one word: "
        "`ESCALATE` if it violates a policy, or `PASS` if it is compliant or routine noise."
    )


class PolicyPromptedLlmBaseline:
    def __init__(self, client: Any, name: str = "policy_prompted_e2b") -> None:
        self.client = client
        self.name = name
        self.log_odds_threshold = 0.0

    def fit_calibration(
        self,
        cal_events: Sequence[dict[str, Any]],
        policies: Sequence[PolicyRule],
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        sys_prompt = format_system_policy_prompt(policies)
        scores: list[float] = []
        is_pos: list[bool] = []
        total = len(cal_events)
        for i, row in enumerate(cal_events, 1):
            dec = self.client.evaluate_with_system(sys_prompt, f"Event: {row['text']}")
            score = float(dec.log_odds) if dec.log_odds is not None else (5.0 if dec.decision == "ESCALATE" else -5.0)
            scores.append(score)
            is_pos.append(row["label"] == "POLICY_VIOLATION")
            if progress_cb is not None and (i % 100 == 0 or i == total):
                progress_cb("cal", i, total)
        self.log_odds_threshold = _best_f1_threshold(scores, is_pos)
        return {"log_odds_threshold": round(self.log_odds_threshold, 4)}

    def predict(
        self,
        events: Sequence[dict[str, Any]],
        policies: Sequence[PolicyRule],
        progress_cb: Any = None,
    ) -> BaselineRunOutput:
        sys_prompt = format_system_policy_prompt(policies)
        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []
        lats: list[float] = []
        prompt_toks = 0
        comp_toks = 0
        total = len(events)
        for i, row in enumerate(events, 1):
            dec = self.client.evaluate_with_system(sys_prompt, f"Event: {row['text']}")
            lat = float(dec.latency_ms)
            lats.append(lat)
            prompt_toks += int(getattr(dec, "prompt_tokens", 0))
            comp_toks += int(getattr(dec, "completion_tokens", 0))
            if dec.log_odds is not None:
                esc = float(dec.log_odds) >= self.log_odds_threshold
            else:
                esc = dec.decision == "ESCALATE"
            records.append(
                {
                    "event_id": row["event_id"],
                    "label": row["label"],
                    "violation_type": row["violation_type"],
                    "policy_id": row.get("policy_id"),
                    "predicted": "ESCALATE" if esc else "PASS",
                    "predicted_policy_id": None,
                    "latency_ms": round(lat, 4),
                }
            )
            if progress_cb is not None and (i % 100 == 0 or i == total):
                progress_cb("test", i, total)
        wall = time.perf_counter() - t0
        return BaselineRunOutput(
            name=self.name,
            records=records,
            latencies_ms=lats,
            llm_calls=len(events),
            tier1_calls=len(events),
            tier2_screen_calls=0,
            tier2_explain_calls=0,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            wall_clock_sec=wall,
            calibration={"log_odds_threshold": round(self.log_odds_threshold, 4)},
        )


# ---------------------------------------------------------------------------
# (e) NonAttention Multi-Policy Cascade (wraps ComplianceWatchdog + ablations)
# ---------------------------------------------------------------------------

class _NoOpTier1Client:
    """Used for Ablation e1 (skip_tier1=True): routes wakes directly to batched Tier-2."""

    def evaluate(self, chunk_text: str) -> Any:
        from nonattention.clients.gemma_gate import GateDecision

        return GateDecision(decision="PASS", latency_ms=0.0, log_odds=-5.0, raw="PASS")


class NonAttentionCascadeBaseline:
    def __init__(
        self,
        *,
        client: Any,
        embedder: Any,
        verifier: Any,
        name: str = "nonattention_cascade",
        top_k_policies: int = 3,
        batch_size: int = 0,
        pulse_k: int = 32,
        skip_tier1: bool = False,
    ) -> None:
        self.client = _NoOpTier1Client() if skip_tier1 else client
        self.embedder = embedder
        self.verifier = verifier
        self.name = name
        self.top_k_policies = top_k_policies
        self.batch_size = batch_size
        self.pulse_k = pulse_k
        self.skip_tier1 = skip_tier1
        self.tau_novelty = 0.16
        self.tau_tier2_novelty = 0.18
        self.tau_embed = 0.25

    def fit_calibration(self, cal_events: Sequence[dict[str, Any]], policies: Sequence[PolicyRule]) -> dict[str, Any]:
        bank = RoutinePrototypeBank(max_prototypes=24)
        pol_vecs = [self.embedder.embed(p.rule)[0] for p in policies]
        bg_nov: list[float] = []
        pos_nov: list[float] = []
        pos_cos: list[float] = []

        for row in cal_events:
            vec, _ = self.embedder.embed(str(row["text"]))
            nov = float(bank.novelty(vec))
            max_cos = max(
                (float(sum(float(a) * float(b) for a, b in zip(vec, pv))) for pv in pol_vecs),
                default=0.0,
            )
            if row["label"] == "POLICY_VIOLATION":
                pos_nov.append(nov)
                pos_cos.append(max_cos)
            elif row["label"] == "BACKGROUND":
                bg_nov.append(nov)
                bank.update(vec, merge_novelty_threshold=0.20)

        if pos_nov:
            self.tau_novelty = round(max(0.08, min(0.40, min(pos_nov) * 0.90)), 4)
            self.tau_tier2_novelty = self.tau_novelty
        if pos_cos:
            self.tau_embed = round(max(0.15, min(0.65, min(pos_cos) * 0.95)), 4)
        return {
            "tau_novelty": self.tau_novelty,
            "tau_tier2_novelty": self.tau_tier2_novelty,
            "tau_embed": self.tau_embed,
            "skip_tier1": self.skip_tier1,
            "tier2_fast_screen": bool(getattr(self.verifier, "fast_screen", False)),
        }

    def predict(
        self,
        events: Sequence[dict[str, Any]],
        policies: Sequence[PolicyRule],
        progress_cb: Any = None,
    ) -> BaselineRunOutput:
        wd = ComplianceWatchdog(
            policies=list(policies),
            client=self.client,
            embedder=self.embedder,
            verifier=self.verifier,
            tau_novelty=self.tau_novelty,
            tau_tier2_novelty=self.tau_tier2_novelty,
            tau_embed=self.tau_embed,
            top_k_policies=self.top_k_policies,
            batch_size=self.batch_size,
            warmup_events=8,
            pulse_k=self.pulse_k,
            max_prototypes=24,
        )
        t0 = time.perf_counter()
        t2_screen_before = int(getattr(self.verifier, "screen_calls", 0))
        t2_explain_before = int(getattr(self.verifier, "explain_calls", 0))

        ev_results: list[dict[str, Any]] = []
        total = len(events)
        for idx, row in enumerate(events):
            ing = _to_ingested_event(row, idx=idx)
            ev_results.append(wd.process_event(ing))
            if progress_cb is not None and ((idx + 1) % 100 == 0 or idx + 1 == total):
                progress_cb("stream+tier1", idx + 1, total)
        wd.flush(progress_cb=progress_cb)
        wall = time.perf_counter() - t0

        alert_by_event: dict[str, dict[str, Any]] = {a["event_id"]: a for a in wd.alerts}
        t2_screen = int(getattr(self.verifier, "screen_calls", 0)) - t2_screen_before
        t2_explain = int(getattr(self.verifier, "explain_calls", 0)) - t2_explain_before
        t1_calls = 0 if self.skip_tier1 else wd.tier1_calls
        total_llm = t1_calls + t2_screen + t2_explain

        records: list[dict[str, Any]] = []
        lats: list[float] = []
        for row, ev_res in zip(events, ev_results):
            alert = alert_by_event.get(row["event_id"])
            lat = float(ev_res.get("latency_ms", 0.0)) + float(
                wd.tier2_latency_by_event.get(row["event_id"], 0.0)
            )
            lats.append(lat)
            records.append(
                {
                    "event_id": row["event_id"],
                    "label": row["label"],
                    "violation_type": row["violation_type"],
                    "policy_id": row.get("policy_id"),
                    "predicted": "ESCALATE" if alert is not None else "PASS",
                    "predicted_policy_id": alert.get("policy_id") if alert is not None else None,
                    "latency_ms": round(lat, 4),
                }
            )
        return BaselineRunOutput(
            name=self.name,
            records=records,
            latencies_ms=lats,
            llm_calls=total_llm,
            tier1_calls=t1_calls,
            tier2_screen_calls=t2_screen,
            tier2_explain_calls=t2_explain,
            prompt_tokens=wd.prompt_tokens,
            completion_tokens=wd.completion_tokens,
            wall_clock_sec=wall,
            calibration={
                "tau_novelty": self.tau_novelty,
                "tau_embed": self.tau_embed,
                "skip_tier1": self.skip_tier1,
                "tier2_fast_screen": bool(getattr(self.verifier, "fast_screen", False)),
            },
        )
