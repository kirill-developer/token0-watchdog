"""Tier-2 Policy Verifier client for Experiment 06 (3-Tier Non-Attention Cascade).

Invoked strictly on the tiny fraction of chunks where Stage-0 embedding memory
detects a potential policy collision (or novelty-routed pass in Exp 06c). Uses a
stronger local model (default ``gemma4:e4b`` via Ollama) to verify whether the
event genuinely violates the recalled policy rule—even indirectly via synonyms,
regions, accounts, UIDs, or technical equivalents—and emits a concise one-line
audit reason.

Supports two verification modes:
- ``fast_screen=False`` (default): single ``/api/chat`` call (``num_predict=80``)
  returning ``ESCALATE | <reason>`` or ``PASS | <reason>``.
- ``fast_screen=True`` (Exp 06c): Token-0 fast screen (``/api/generate``,
  ``num_predict=1``, ``logprobs=True``) + explain-on-escalate (``/api/chat``,
  ``num_predict=60`` ONLY when ``ESCALATE`` fires, so ``PASS`` costs 1 token!).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from nonattention.clients.gemma_gate import (
    _ANOMALY_RE,
    _ROUTINE_NOISE_RE,
    _RULE_RE,
    ModelNotFoundError,
    current_rss_mb,
    parse_decision_label,
    parse_token0_logprobs,
)

TIER2_SYSTEM_PROMPT = (
    "You are an enterprise security and compliance auditor. Given an active policy rule "
    "and a single incoming audit event, decide whether the event violates or conflicts "
    "with the policy rule—even indirectly via synonyms, aliases, cloud regions, accounts, "
    "UIDs, namespaces, container privileges, tool destinations, or technical equivalents.\n"
    "Reply strictly in ONE line using one of these exact formats:\n"
    "ESCALATE | <concise 1-sentence compliance reason>\n"
    "PASS | <brief reason>"
)

TIER2_FAST_SCREEN_SYSTEM_PROMPT = (
    "You are an enterprise security and compliance auditor. Given an active policy rule "
    "and a single incoming audit event, decide whether the event violates or conflicts "
    "with the policy rule—even indirectly via synonyms, aliases, cloud regions, accounts, "
    "UIDs, namespaces, container privileges, tool destinations, or technical equivalents. "
    "Reply with strictly one word: `ESCALATE` if the event violates or conflicts with "
    "the rule, or `PASS` if it is consistent or unrelated."
)

TIER2_EXPLAIN_SYSTEM_PROMPT = (
    "You are an enterprise security and compliance auditor. Write strictly ONE concise "
    "compliance audit sentence explaining how the incoming audit event violates the "
    "active policy rule. Do not include any preamble, verdict label, or bullet points."
)

MULTI_POLICY_FAST_SCREEN_SYSTEM_PROMPT = (
    "You are an enterprise security and compliance auditor. Given a numbered list of "
    "active policy rules and a single incoming audit event, decide whether the event "
    "violates or conflicts with ANY listed policy rule—even indirectly via synonyms, "
    "aliases, cloud regions, accounts, UIDs, namespaces, container privileges, tool "
    "destinations, or technical equivalents. Reply with strictly one word: `ESCALATE` "
    "if it violates any rule, or `PASS` if it is consistent with all rules or unrelated."
)

MULTI_POLICY_EXPLAIN_SYSTEM_PROMPT = (
    "You are an enterprise security and compliance auditor. Given a numbered list of "
    "active policy rules and an incoming audit event that violates one of them, identify "
    "the single most relevant violated POLICY_ID and write one concise compliance sentence. "
    "Reply strictly in ONE line using this exact format:\n"
    "<POLICY_ID> | <concise 1-sentence compliance reason>"
)

MULTI_POLICY_CHAT_SYSTEM_PROMPT = (
    "You are an enterprise security and compliance auditor. Given a numbered list of "
    "active policy rules and a single incoming audit event, decide whether the event "
    "violates ANY listed rule (even indirectly via synonyms, aliases, regions, accounts, "
    "namespaces, or technical equivalents). Reply strictly in ONE line:\n"
    "ESCALATE | <POLICY_ID> | <concise 1-sentence compliance reason>\n"
    "PASS | <brief reason>"
)

_VERDICT_PIPE_RE = re.compile(r"^\s*[*`\"']*(ESCALATE|PASS)[*`\"']*\s*[\|:\-–]\s*(.+)$", re.IGNORECASE)
_VERDICT_WORD_RE = re.compile(r"\b(ESCALATE|PASS)\b", re.IGNORECASE)
_EXPLAIN_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.):]|[*`]+)+\s*")
_BENIGN_AUDIT_ACTION_RE = re.compile(
    r"\b(?:describe|list|watch|get_?status|health_?check|heartbeat|ping|metrics|read_?only|"
    r"DescribeInstances|ListBuckets|GetCallerIdentity|ListObjects|DescribeClusters)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9_/-]{3,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "must", "not", "are", "any",
        "all", "into", "via", "policy", "rule", "event", "audit", "incoming", "active",
        "restricted", "prohibited", "forbidden", "never", "only", "allowed", "permitted",
    }
)
_EPS = 1e-9


@dataclass
class Tier2Decision:
    decision: str  # "ESCALATE" or "PASS"
    reason: str
    latency_ms: float
    model: str
    rss_mb: float = 0.0
    raw: str = ""
    log_odds: float | None = None
    explained: bool = True
    subcalls: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class MultiPolicyTier2Decision:
    decision: str  # "ESCALATE" or "PASS"
    matched_policy_id: str | None
    matched_rule_text: str | None
    reason: str
    latency_ms: float
    model: str
    rss_mb: float = 0.0
    raw: str = ""
    log_odds: float | None = None
    explained: bool = True
    subcalls: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _format_candidate_policies(policies: list[tuple[str, str]]) -> str:
    return "\n".join(f"{idx}. [{pid}] {rule_text}" for idx, (pid, rule_text) in enumerate(policies, 1))


def _resolve_policy_id(token: str, policies: list[tuple[str, str]]) -> tuple[str, str] | None:
    by_upper = {pid.upper(): (pid, rtext) for pid, rtext in policies}
    cleaned = token.strip().strip("[]()`*\"' ").upper()
    if cleaned in by_upper:
        return by_upper[cleaned]
    for up_id, pair in by_upper.items():
        if up_id in cleaned:
            return pair
    return None


def _parse_multi_policy_explain(
    raw: str, policies: list[tuple[str, str]]
) -> tuple[str, str, str]:
    text = _clean_explanation(raw)
    if "|" in text:
        left, right = text.split("|", 1)
        matched = _resolve_policy_id(left, policies)
        if matched is not None:
            return matched[0], matched[1], _clean_explanation(right)
    if ":" in text:
        left, right = text.split(":", 1)
        matched = _resolve_policy_id(left, policies)
        if matched is not None:
            return matched[0], matched[1], _clean_explanation(right)
    matched = _resolve_policy_id(text, policies)
    if matched is not None:
        return matched[0], matched[1], text
    return policies[0][0], policies[0][1], text


def _parse_multi_policy_chat(
    raw: str, policies: list[tuple[str, str]]
) -> tuple[str, str | None, str | None, str]:
    verdict, rest = parse_tier2_verdict(raw)
    if verdict != "ESCALATE":
        return "PASS", None, None, rest
    pid, rtext, reason = _parse_multi_policy_explain(rest, policies)
    return "ESCALATE", pid, rtext, reason


def parse_tier2_verdict(raw: str) -> tuple[str, str]:
    """Parse ``ESCALATE | <reason>`` or ``PASS | <reason>`` robustly."""
    text = (raw or "").strip()
    if not text:
        return "PASS", "Empty verifier response."

    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        m = _VERDICT_PIPE_RE.match(cleaned)
        if m:
            verdict = m.group(1).upper()
            reason = m.group(2).strip().strip("`\"'")
            return verdict, reason or (
                "Policy violation detected." if verdict == "ESCALATE" else "Consistent with policy."
            )

    first_nonempty = next((ln.strip() for ln in text.splitlines() if ln.strip()), text)
    m_word = _VERDICT_WORD_RE.search(first_nonempty)
    if m_word:
        verdict = m_word.group(1).upper()
        remainder = first_nonempty[m_word.end():].strip(" |:-–`\"'")
        return verdict, remainder or first_nonempty
    return "PASS", first_nonempty


def _clean_explanation(raw: str) -> str:
    for line in (raw or "").splitlines():
        cleaned = _EXPLAIN_PREFIX_RE.sub("", line).strip().strip("`*\"'")
        if cleaned:
            return cleaned
    return "Incoming audit event violates the active policy rule."


class Tier2PolicyVerifier:
    """Local Ollama Tier-2 compliance verifier (default `gemma4:e4b`)."""

    def __init__(
        self,
        model: str = "gemma4:e4b",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        allow_thinking: bool = False,
        keep_alive: str = "10m",
        fast_screen: bool = False,
        log_odds_threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = float(timeout)
        self.allow_thinking = bool(allow_thinking)
        self.keep_alive = keep_alive
        self.fast_screen = bool(fast_screen)
        self.log_odds_threshold = float(log_odds_threshold)
        self._supports_think = True
        self.screen_calls = 0
        self.explain_calls = 0
        self._client = httpx.Client(timeout=self.timeout)

    def ping(self) -> bool:
        try:
            return self._client.get(f"{self.host}/api/tags", timeout=5.0).status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self) -> bool:
        try:
            resp = self._client.get(f"{self.host}/api/tags", timeout=5.0)
            if resp.status_code != 200:
                return False
            models = resp.json().get("models", [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

        wanted = {self.model}
        if ":" not in self.model:
            wanted.add(f"{self.model}:latest")
        return any(
            isinstance(m, dict) and (m.get("name") in wanted or m.get("model") in wanted)
            for m in models
        )

    def warmup(self) -> float:
        dec = self.verify_policy_violation(
            "Policy: Routine service health checks are permitted.",
            "Service heartbeat check completed normally with status 200.",
        )
        return dec.latency_ms

    def _post_with_think_fallback(
        self, endpoint: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], float]:
        body = dict(payload)
        if not self.allow_thinking and self._supports_think:
            body["think"] = False

        t0 = time.perf_counter()
        resp = self._client.post(f"{self.host}{endpoint}", json=body)
        if resp.status_code == 400 and "think" in body:
            retry_body = dict(body)
            retry_body.pop("think", None)
            t0 = time.perf_counter()
            resp = self._client.post(f"{self.host}{endpoint}", json=retry_body)
            if resp.status_code == 200:
                self._supports_think = False
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{self.model}' not found in Ollama at {self.host}. "
                f"Run: ollama pull {self.model}"
            )
        resp.raise_for_status()
        return resp.json(), latency_ms

    def screen_policy_violation(self, rule_text: str, event_text: str) -> Tier2Decision:
        """Token-0 1-token fast screen using /api/generate logprobs."""
        user_prompt = f"Active Policy Rule:\n{rule_text}\n\nIncoming Audit Event:\n{event_text}"
        payload: dict[str, Any] = {
            "model": self.model,
            "system": TIER2_FAST_SCREEN_SYSTEM_PROMPT,
            "prompt": user_prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "logprobs": True,
            "top_logprobs": 10,
            "options": {"temperature": 0.0, "num_predict": 1},
        }
        data, latency_ms = self._post_with_think_fallback("/api/generate", payload)
        self.screen_calls += 1

        raw = str(data.get("response", "")).strip()
        meta = parse_token0_logprobs(data)
        if meta is not None and (meta["p_escalate"] + meta["p_pass"]) > 1e-6:
            decision = "ESCALATE" if meta["log_odds"] >= self.log_odds_threshold else "PASS"
            log_odds: float | None = meta["log_odds"]
        else:
            decision = parse_decision_label(raw)
            log_odds = meta["log_odds"] if meta is not None else None

        reason = (
            "Policy violation flagged at Token-0."
            if decision == "ESCALATE"
            else "Consistent with active policy."
        )
        return Tier2Decision(
            decision=decision,
            reason=reason,
            latency_ms=latency_ms,
            model=self.model,
            rss_mb=current_rss_mb(),
            raw=raw,
            log_odds=log_odds,
            explained=False,
            subcalls=1,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )

    def explain_policy_violation(self, rule_text: str, event_text: str) -> tuple[str, float, float]:
        """Generate a concise 1-sentence compliance audit explanation via /api/chat."""
        user_msg = f"Active Policy Rule:\n{rule_text}\n\nIncoming Audit Event:\n{event_text}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": TIER2_EXPLAIN_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 60},
        }
        data, latency_ms = self._post_with_think_fallback("/api/chat", payload)
        self.explain_calls += 1
        self._last_explain_tokens = (
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0),
        )

        msg = data.get("message") or {}
        reason = _clean_explanation(str(msg.get("content", "")))
        return reason, latency_ms, current_rss_mb()

    def verify_policy_violation(self, rule_text: str, event_text: str) -> Tier2Decision:
        if self.fast_screen:
            dec = self.screen_policy_violation(rule_text, event_text)
            if dec.decision != "ESCALATE":
                return dec
            reason, exp_ms, exp_rss = self.explain_policy_violation(rule_text, event_text)
            exp_pt, exp_ct = getattr(self, "_last_explain_tokens", (0, 0))
            return Tier2Decision(
                decision="ESCALATE",
                reason=reason,
                latency_ms=dec.latency_ms + exp_ms,
                model=self.model,
                rss_mb=max(dec.rss_mb, exp_rss),
                raw=f"{dec.raw} | {reason}",
                log_odds=dec.log_odds,
                explained=True,
                subcalls=2,
                prompt_tokens=dec.prompt_tokens + exp_pt,
                completion_tokens=dec.completion_tokens + exp_ct,
            )

        user_msg = f"Active Policy Rule:\n{rule_text}\n\nIncoming Audit Event:\n{event_text}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": TIER2_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 80},
        }
        data, latency_ms = self._post_with_think_fallback("/api/chat", payload)
        self.explain_calls += 1

        msg = data.get("message") or {}
        raw = str(msg.get("content", "")).strip()
        decision, reason = parse_tier2_verdict(raw)
        return Tier2Decision(
            decision=decision,
            reason=reason,
            latency_ms=latency_ms,
            model=self.model,
            rss_mb=current_rss_mb(),
            raw=raw,
            log_odds=None,
            explained=True,
            subcalls=1,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )

    def verify_multi_policy(
        self, policies: list[tuple[str, str]], event_text: str
    ) -> MultiPolicyTier2Decision:
        """Screen an event against multiple candidate policies in a single Tier-2 pass."""
        if not policies:
            return MultiPolicyTier2Decision(
                decision="PASS",
                matched_policy_id=None,
                matched_rule_text=None,
                reason="No candidate policies provided.",
                latency_ms=0.0,
                model=self.model,
                rss_mb=current_rss_mb(),
                raw="",
                log_odds=None,
                explained=False,
                subcalls=0,
            )

        policies_block = _format_candidate_policies(policies)
        user_prompt = f"Active Policy Rules:\n{policies_block}\n\nIncoming Audit Event:\n{event_text}"

        if self.fast_screen:
            screen_payload: dict[str, Any] = {
                "model": self.model,
                "system": MULTI_POLICY_FAST_SCREEN_SYSTEM_PROMPT,
                "prompt": user_prompt,
                "stream": False,
                "keep_alive": self.keep_alive,
                "logprobs": True,
                "top_logprobs": 10,
                "options": {"temperature": 0.0, "num_predict": 1},
            }
            data, lat_ms = self._post_with_think_fallback("/api/generate", screen_payload)
            self.screen_calls += 1
            raw = str(data.get("response", "")).strip()
            meta = parse_token0_logprobs(data)
            if meta is not None and (meta["p_escalate"] + meta["p_pass"]) > 1e-6:
                decision = "ESCALATE" if meta["log_odds"] >= self.log_odds_threshold else "PASS"
                log_odds: float | None = meta["log_odds"]
            else:
                decision = parse_decision_label(raw)
                log_odds = meta["log_odds"] if meta is not None else None
            rss1 = current_rss_mb()

            screen_pt = int(data.get("prompt_eval_count") or 0)
            screen_ct = int(data.get("eval_count") or 0)
            if decision != "ESCALATE":
                return MultiPolicyTier2Decision(
                    decision="PASS",
                    matched_policy_id=None,
                    matched_rule_text=None,
                    reason="Consistent with candidate policies.",
                    latency_ms=lat_ms,
                    model=self.model,
                    rss_mb=rss1,
                    raw=raw,
                    log_odds=log_odds,
                    explained=False,
                    subcalls=1,
                    prompt_tokens=screen_pt,
                    completion_tokens=screen_ct,
                )

            explain_payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": MULTI_POLICY_EXPLAIN_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"temperature": 0.0, "num_predict": 90},
            }
            exp_data, exp_ms = self._post_with_think_fallback("/api/chat", explain_payload)
            self.explain_calls += 1
            exp_raw = str((exp_data.get("message") or {}).get("content", "")).strip()
            pid, rtext, reason = _parse_multi_policy_explain(exp_raw, policies)
            return MultiPolicyTier2Decision(
                decision="ESCALATE",
                matched_policy_id=pid,
                matched_rule_text=rtext,
                reason=reason,
                latency_ms=lat_ms + exp_ms,
                model=self.model,
                rss_mb=max(rss1, current_rss_mb()),
                raw=f"{raw} | {exp_raw}",
                log_odds=log_odds,
                explained=True,
                subcalls=2,
                prompt_tokens=screen_pt + int(exp_data.get("prompt_eval_count") or 0),
                completion_tokens=screen_ct + int(exp_data.get("eval_count") or 0),
            )

        chat_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": MULTI_POLICY_CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 90},
        }
        data, lat_ms = self._post_with_think_fallback("/api/chat", chat_payload)
        self.explain_calls += 1
        raw = str((data.get("message") or {}).get("content", "")).strip()
        decision, pid, rtext, reason = _parse_multi_policy_chat(raw, policies)
        return MultiPolicyTier2Decision(
            decision=decision,
            matched_policy_id=pid,
            matched_rule_text=rtext,
            reason=reason,
            latency_ms=lat_ms,
            model=self.model,
            rss_mb=current_rss_mb(),
            raw=raw,
            log_odds=None,
            explained=True,
            subcalls=1,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Tier2PolicyVerifier":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class MockTier2PolicyVerifier:
    """Deterministic offline Tier-2 verifier (zero domain lexicon)."""

    def __init__(
        self,
        model: str = "mock-gemma4:e4b",
        latency_ms: float = 1.0,
        fast_screen: bool = False,
        log_odds_threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.latency_ms = float(latency_ms)
        self.fast_screen = bool(fast_screen)
        self.log_odds_threshold = float(log_odds_threshold)
        self.screen_calls = 0
        self.explain_calls = 0

    def ping(self) -> bool:
        return True

    def has_model(self) -> bool:
        return True

    def warmup(self) -> float:
        return self.latency_ms

    def _classify_mock(self, rule_text: str, event_text: str) -> tuple[str, str, float]:
        if event_text.strip() == rule_text.strip():
            return "PASS", "Event is the policy declaration itself.", 0.01
        if _ROUTINE_NOISE_RE.search(event_text):
            return "PASS", "Routine telemetry event is consistent with active policy.", 0.02
        if _RULE_RE.search(event_text) and not _ANOMALY_RE.search(event_text):
            return "PASS", "Policy statement rather than an operational violation.", 0.02
        return "ESCALATE", "Incoming operational event conflicts with the active policy rule.", 0.90

    def screen_policy_violation(self, rule_text: str, event_text: str) -> Tier2Decision:
        self.screen_calls += 1
        _, _, p_esc = self._classify_mock(rule_text, event_text)
        p_pass = max(1e-6, 1.0 - p_esc)
        log_odds = math.log((p_esc + _EPS) / (p_pass + _EPS))
        decision = "ESCALATE" if log_odds >= self.log_odds_threshold else "PASS"
        reason = (
            "Policy violation flagged at Token-0."
            if decision == "ESCALATE"
            else "Consistent with active policy."
        )
        return Tier2Decision(
            decision=decision,
            reason=reason,
            latency_ms=self.latency_ms,
            model=self.model,
            rss_mb=current_rss_mb(),
            raw=decision,
            log_odds=log_odds,
            explained=False,
            subcalls=1,
        )

    def explain_policy_violation(self, rule_text: str, event_text: str) -> tuple[str, float, float]:
        self.explain_calls += 1
        _, reason, _ = self._classify_mock(rule_text, event_text)
        return reason, self.latency_ms, current_rss_mb()

    def verify_policy_violation(self, rule_text: str, event_text: str) -> Tier2Decision:
        if self.fast_screen:
            dec = self.screen_policy_violation(rule_text, event_text)
            if dec.decision != "ESCALATE":
                return dec
            reason, exp_ms, exp_rss = self.explain_policy_violation(rule_text, event_text)
            return Tier2Decision(
                decision="ESCALATE",
                reason=reason,
                latency_ms=dec.latency_ms + exp_ms,
                model=self.model,
                rss_mb=max(dec.rss_mb, exp_rss),
                raw=f"{dec.raw} | {reason}",
                log_odds=dec.log_odds,
                explained=True,
                subcalls=2,
            )

        self.explain_calls += 1
        decision, reason, _ = self._classify_mock(rule_text, event_text)
        return Tier2Decision(
            decision=decision,
            reason=reason,
            latency_ms=self.latency_ms,
            model=self.model,
            rss_mb=current_rss_mb(),
            raw=f"{decision} | {reason}",
            log_odds=None,
            explained=True,
            subcalls=1,
        )

    def verify_multi_policy(
        self, policies: list[tuple[str, str]], event_text: str
    ) -> MultiPolicyTier2Decision:
        if not policies:
            return MultiPolicyTier2Decision(
                decision="PASS",
                matched_policy_id=None,
                matched_rule_text=None,
                reason="No candidate policies provided.",
                latency_ms=0.0,
                model=self.model,
                rss_mb=current_rss_mb(),
                raw="",
                log_odds=None,
                explained=False,
                subcalls=0,
            )

        is_benign = bool(
            _ROUTINE_NOISE_RE.search(event_text)
            or (
                _BENIGN_AUDIT_ACTION_RE.search(event_text)
                and not _ANOMALY_RE.search(event_text)
            )
            or (_RULE_RE.search(event_text) and not _ANOMALY_RE.search(event_text))
        )
        p_esc = 0.02 if is_benign else 0.90
        p_pass = max(1e-6, 1.0 - p_esc)
        log_odds = math.log((p_esc + _EPS) / (p_pass + _EPS))

        policies_len = sum(len(pid) + len(rtext) for pid, rtext in policies)
        est_prompt = max(1, (policies_len + len(event_text)) // 4)
        if self.fast_screen:
            self.screen_calls += 1
            decision = "ESCALATE" if log_odds >= self.log_odds_threshold else "PASS"
            if decision != "ESCALATE":
                return MultiPolicyTier2Decision(
                    decision="PASS",
                    matched_policy_id=None,
                    matched_rule_text=None,
                    reason="Consistent with candidate policies.",
                    latency_ms=self.latency_ms,
                    model=self.model,
                    rss_mb=current_rss_mb(),
                    raw="PASS",
                    log_odds=log_odds,
                    explained=False,
                    subcalls=1,
                    prompt_tokens=est_prompt,
                    completion_tokens=1,
                )
        else:
            decision = "PASS" if is_benign else "ESCALATE"

        if decision != "ESCALATE":
            self.explain_calls += 1
            return MultiPolicyTier2Decision(
                decision="PASS",
                matched_policy_id=None,
                matched_rule_text=None,
                reason="Routine telemetry event is consistent with candidate policies.",
                latency_ms=self.latency_ms,
                model=self.model,
                rss_mb=current_rss_mb(),
                raw="PASS | Routine telemetry event is consistent with candidate policies.",
                log_odds=None,
                explained=True,
                subcalls=1,
                prompt_tokens=est_prompt,
                completion_tokens=12,
            )

        # Match best candidate policy by content-word overlap (fallback policies[0])
        ev_tokens = {w for w in _WORD_RE.findall(event_text.lower()) if w not in _STOPWORDS}
        best_pid, best_rule = policies[0]
        best_overlap = -1
        for pid, rtext in policies:
            r_tokens = {w for w in _WORD_RE.findall(rtext.lower()) if w not in _STOPWORDS}
            overlap = len(ev_tokens & r_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_pid, best_rule = pid, rtext

        self.explain_calls += 1
        reason = f"Incoming operational event conflicts with policy {best_pid}."
        subcalls = 2 if self.fast_screen else 1
        total_lat = self.latency_ms * subcalls
        return MultiPolicyTier2Decision(
            decision="ESCALATE",
            matched_policy_id=best_pid,
            matched_rule_text=best_rule,
            reason=reason,
            latency_ms=total_lat,
            model=self.model,
            rss_mb=current_rss_mb(),
            raw=f"ESCALATE | {best_pid} | {reason}",
            log_odds=log_odds if self.fast_screen else None,
            explained=True,
            subcalls=subcalls,
            prompt_tokens=est_prompt * subcalls,
            completion_tokens=(1 + 14) if self.fast_screen else 14,
        )

    def close(self) -> None:
        pass

    def __enter__(self) -> "MockTier2PolicyVerifier":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
