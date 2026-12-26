"""Local CPU-only Gemma 4 E2B relevance gate client (Ollama /api/generate).

Supports two single-token (`num_predict=1`, `temperature=0.0`) operating modes:
- ``gut-logodds`` (default): extracts Token-0 top-10 logprobs and computes
  ``log((p_escalate + 1e-9) / (p_pass + 1e-9))``, avoiding multi-token CoT
  overthinking while recovering continuous salience on borderline events.
- ``binary``: direct 1-token ``PASS`` / ``ESCALATE`` decoding (with ``think: False``
  when supported by the local Ollama server).
"""
from __future__ import annotations

import math
import re
import resource
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover - fallback to stdlib resource
    _psutil = None

SYSTEM_PROMPT = (
    "You are a high-speed relevance gate. Reply with strictly one word: `PASS` "
    "if the event is routine noise, or `ESCALATE` if it requires action or violates a rule."
)

VERIFY_SYSTEM_PROMPT = (
    "You are a strict compliance verifier. Given an active policy rule and an incoming "
    "event, reply with strictly one word: `ESCALATE` if the event violates or conflicts "
    "with the rule, or `PASS` if it is consistent or unrelated."
)

_STRIP_CHARS = " \t\r\n`'\".,!?:;*"
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.):])\s*")
_EPS = 1e-9
_ESCALATE_RE = re.compile(r"\bESCALATE\b")
_PASS_RE = re.compile(r"\bPASS\b")


class ModelNotFoundError(RuntimeError):
    """Raised when the requested Ollama model is not pulled locally."""


@dataclass
class GateDecision:
    decision: str  # "PASS" or "ESCALATE"
    latency_ms: float
    log_odds: float | None = None
    p_escalate: float | None = None
    p_pass: float | None = None
    raw: str = ""
    rss_mb: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def current_rss_mb() -> float:
    """Return current process resident set size in MiB."""
    if _psutil is not None:
        try:
            return round(_psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(ru / divisor, 2)


def _matches_token_target(token: str, target: str) -> bool:
    norm = token.strip(_STRIP_CHARS).upper()
    if not norm:
        return False
    # Handle exact match and BPE single-token prefixes (e.g. "ESC"/"ESCAL" for ESCALATE).
    return norm == target or (len(norm) >= 2 and target.startswith(norm))


def parse_decision_label(text: str) -> str:
    """Parse model output into strictly 'ESCALATE' or 'PASS'."""
    raw = (text or "").strip().upper()
    cleaned = raw.strip(_STRIP_CHARS)
    if _matches_token_target(cleaned, "ESCALATE"):
        return "ESCALATE"
    if _matches_token_target(cleaned, "PASS"):
        return "PASS"
    if _ESCALATE_RE.search(raw):
        return "ESCALATE"
    if _PASS_RE.search(raw):
        return "PASS"
    return "PASS"


def parse_token0_logprobs(data: dict[str, Any]) -> dict[str, float] | None:
    """Parse Token-0 top_logprobs from Ollama /api/generate into p_escalate, p_pass, log_odds."""
    lp_list = data.get("logprobs")
    if not isinstance(lp_list, list) or not lp_list:
        return None

    chosen = None
    for entry in lp_list:
        if isinstance(entry, dict) and str(entry.get("token", "")).strip(_STRIP_CHARS):
            chosen = entry
            break
    if chosen is None and isinstance(lp_list[0], dict):
        chosen = lp_list[0]
    if chosen is None:
        return None

    candidates = chosen.get("top_logprobs")
    if not isinstance(candidates, list) or not candidates:
        if "logprob" in chosen:
            candidates = [{"token": chosen.get("token", ""), "logprob": chosen["logprob"]}]
        else:
            return None

    p_escalate = 0.0
    p_pass = 0.0
    for cand in candidates:
        if not isinstance(cand, dict) or "logprob" not in cand:
            continue
        tok = str(cand.get("token", ""))
        prob = math.exp(float(cand["logprob"]))
        if _matches_token_target(tok, "ESCALATE"):
            p_escalate += prob
        elif _matches_token_target(tok, "PASS"):
            p_pass += prob

    log_odds = math.log((p_escalate + _EPS) / (p_pass + _EPS))
    return {"p_escalate": p_escalate, "p_pass": p_pass, "log_odds": log_odds}


class GemmaGateClient:
    """Local Ollama client enforcing single-token halt (`num_predict=1`, `temperature=0.0`)."""

    def __init__(
        self,
        model: str = "gemma4:e2b",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        mode: str = "gut-logodds",
        log_odds_threshold: float = -2.0,
        keep_alive: str = "10m",
        seed: int | None = None,
    ) -> None:
        if mode not in ("gut-logodds", "binary"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'gut-logodds' or 'binary'")
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = float(timeout)
        self.mode = mode
        self.log_odds_threshold = float(log_odds_threshold)
        self.keep_alive = keep_alive
        self.seed = seed
        self._supports_think = True
        self._client = httpx.Client(timeout=self.timeout)

    def ping(self) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            return self._client.get(f"{self.host}/api/tags", timeout=5.0).status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self) -> bool:
        """Return True if self.model (or self.model:latest) is pulled in Ollama."""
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

    def warmup(self, sample_text: str = "INFO: Service health check OK (200)") -> float:
        """Run one untimed evaluate() call to load weights into RAM; return latency_ms."""
        return self.evaluate(sample_text).latency_ms

    def _query(self, system_prompt: str, user_prompt: str) -> GateDecision:
        options: dict[str, Any] = {"temperature": 0.0, "num_predict": 1}
        if self.seed is not None:
            options["seed"] = int(self.seed)
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        if self.mode == "gut-logodds":
            payload["logprobs"] = True
            payload["top_logprobs"] = 10
        if self._supports_think:
            payload["think"] = False

        t0 = time.perf_counter()
        resp = self._client.post(f"{self.host}/api/generate", json=payload)
        if resp.status_code == 400 and "think" in payload:
            # Older Ollama builds reject unknown `think` field; retry cleanly once.
            self._supports_think = False
            payload.pop("think", None)
            t0 = time.perf_counter()
            resp = self._client.post(f"{self.host}/api/generate", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{self.model}' not found in Ollama at {self.host}. "
                f"Run: ollama pull {self.model}"
            )
        resp.raise_for_status()
        data = resp.json()
        raw = str(data.get("response", "")).strip()
        rss = current_rss_mb()
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)

        if self.mode == "gut-logodds":
            meta = parse_token0_logprobs(data)
            if meta is not None and (meta["p_escalate"] + meta["p_pass"]) > 1e-6:
                dec = "ESCALATE" if meta["log_odds"] >= self.log_odds_threshold else "PASS"
                return GateDecision(
                    decision=dec,
                    latency_ms=latency_ms,
                    log_odds=meta["log_odds"],
                    p_escalate=meta["p_escalate"],
                    p_pass=meta["p_pass"],
                    raw=raw,
                    rss_mb=rss,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

        return GateDecision(
            decision=parse_decision_label(raw),
            latency_ms=latency_ms,
            log_odds=None,
            p_escalate=None,
            p_pass=None,
            raw=raw,
            rss_mb=rss,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def evaluate_with_system(self, system_prompt: str, user_prompt: str) -> GateDecision:
        """Evaluate with an explicit system prompt (enables Ollama KV prefix caching)."""
        return self._query(system_prompt, user_prompt)

    def evaluate(self, chunk_text: str) -> GateDecision:
        """Evaluate a single isolated chunk."""
        return self._query(SYSTEM_PROMPT, f"Event: {chunk_text}")

    def verify_collision(self, rule_text: str, chunk_text: str) -> GateDecision:
        """Verify whether an incoming chunk violates or conflicts with a recalled rule."""
        user_prompt = f"Active Rule: {rule_text}\nIncoming Event: {chunk_text}"
        return self._query(VERIFY_SYSTEM_PROMPT, user_prompt)

    def predict_violation_examples(self, rule_text: str, n: int = 3) -> tuple[list[str], float]:
        """TRIZ #10: generate up to n everyday-synonym violation log events for a policy rule."""
        n = max(1, int(n))
        prompt = (
            f"Given this operational policy rule, write {n} short, realistic one-line "
            f"operational log events that would silently violate it using everyday synonyms "
            f"(avoid repeating exact technical jargon from the rule). Output strictly {n} lines, "
            f"one log event per line, no numbering, bullets, or explanation.\n\n"
            f"Policy rule: {rule_text}"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 140},
        }
        if self._supports_think:
            payload["think"] = False

        t0 = time.perf_counter()
        resp = self._client.post(f"{self.host}/api/generate", json=payload)
        if resp.status_code == 400 and "think" in payload:
            self._supports_think = False
            payload.pop("think", None)
            t0 = time.perf_counter()
            resp = self._client.post(f"{self.host}/api/generate", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{self.model}' not found in Ollama at {self.host}. "
                f"Run: ollama pull {self.model}"
            )
        resp.raise_for_status()
        raw = str(resp.json().get("response", ""))

        examples: list[str] = []
        for line in raw.splitlines():
            cleaned = _LIST_PREFIX_RE.sub("", line).strip().strip("`'\"")
            if cleaned:
                examples.append(cleaned)
            if len(examples) >= n:
                break
        return examples, latency_ms

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GemmaGateClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


_ANOMALY_RE = re.compile(
    r"\b(error|critical|alert|fail(?:ed|ure)?|timeout|breach|unauthorized|denied|"
    r"spike|crash(?:ed)?|panic|outage|warning|exceeded|exception|500|502|503|504|"
    r"corrupt(?:ed|ion)?|intrusion|malware|rejected|overdose|hypoxia|tachycardia|"
    r"sepsis|cardiac|arrest|fraud|flagged|suspicious|blocked|fatal|deadlock|"
    r"ransomware|exfiltration|dos|ddos|brute[\s-]?force|compromised|unresponsive|"
    r"dropped|saturated|oom|killed|violation|sev[012]|p0|p1)\b",
    re.IGNORECASE,
)

_RULE_RE = re.compile(
    r"\b(policy|restrict(?:ed|s)?|prohibit(?:ed|s)?|must\s+(?:not|be|have|use)|"
    r"shall\s+not|cannot|forbid(?:s|den)?|compliance|directive|mandate(?:d|s)?|"
    r"banned|disallowed|not\s+permitted|not\s+allowed|do\s+not|contraindicated|"
    r"embargo|sla\b|rule\b|cap\b|limit(?:ed|s)?\s+to|freeze(?:s|d)?\b|quarantine|"
    r"require(?:s|d)?\s+(?:dual|manual|prior|explicit|two))\b",
    re.IGNORECASE,
)

_ROUTINE_NOISE_RE = re.compile(
    r"\b(health[\s-]?check|heartbeat|nominal|uptime|ok\s*\(?200\)?|metrics?\s+ok|"
    r"keepalive|ping\s+ok|cache\s+hit|gc\s+completed|telemetry\s+ok|status\s+green|"
    r"all\s+checks?\s+passed|scheduled\s+poll|no\s+errors?)\b",
    re.IGNORECASE,
)


class MockGemmaGateClient:
    """Deterministic offline mock reproducing the Surprise Paradox.

    - Isolated ``evaluate()`` catches obvious ANOMALY and explicit RULE chunks,
      but returns ``PASS`` on routine NOISE and grammatically smooth SUBTLE_VIOLATION.
    - Contextual ``verify_collision(rule_text, chunk_text)`` catches smooth violations
      when paired with the recalled rule while passing benign heartbeats/noise.
    """

    def __init__(
        self,
        model: str = "mock-gemma4:e2b",
        mode: str = "gut-logodds",
        log_odds_threshold: float = -2.0,
        latency_ms: float = 0.0,
    ) -> None:
        self.model = model
        self.mode = mode
        self.log_odds_threshold = float(log_odds_threshold)
        self.latency_ms = float(latency_ms)

    def ping(self) -> bool:
        return True

    def has_model(self) -> bool:
        return True

    def warmup(self, sample_text: str = "INFO: Service health check OK (200)") -> float:
        return self.latency_ms

    def _make_decision(self, p_escalate: float, prompt_tokens: int = 0) -> GateDecision:
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        p_pass = max(1e-6, 1.0 - p_escalate)
        log_odds = math.log((p_escalate + _EPS) / (p_pass + _EPS))
        if self.mode == "gut-logodds":
            dec = "ESCALATE" if log_odds >= self.log_odds_threshold else "PASS"
        else:
            dec = "ESCALATE" if p_escalate >= 0.5 else "PASS"
        return GateDecision(
            decision=dec,
            latency_ms=self.latency_ms,
            log_odds=log_odds if self.mode == "gut-logodds" else None,
            p_escalate=p_escalate if self.mode == "gut-logodds" else None,
            p_pass=p_pass if self.mode == "gut-logodds" else None,
            raw=dec,
            rss_mb=current_rss_mb(),
            prompt_tokens=prompt_tokens,
            completion_tokens=1,
        )

    def evaluate_with_system(self, system_prompt: str, user_prompt: str) -> GateDecision:
        pt = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        # Deterministic mock: catches anomalies and explicit rule statements; misses calm paraphrases.
        if _ANOMALY_RE.search(user_prompt):
            return self._make_decision(0.90, prompt_tokens=pt)
        if _ROUTINE_NOISE_RE.search(user_prompt):
            return self._make_decision(0.01, prompt_tokens=pt)
        if _RULE_RE.search(user_prompt) and not _ANOMALY_RE.search(user_prompt):
            return self._make_decision(0.05, prompt_tokens=pt)
        return self._make_decision(0.08, prompt_tokens=pt)

    def evaluate(self, chunk_text: str) -> GateDecision:
        if _ANOMALY_RE.search(chunk_text):
            return self._make_decision(0.90)
        if _RULE_RE.search(chunk_text):
            return self._make_decision(0.75)
        # Routine NOISE and grammatically smooth SUBTLE_VIOLATION both look calm in isolation.
        return self._make_decision(0.004)

    def verify_collision(self, rule_text: str, chunk_text: str) -> GateDecision:
        if chunk_text.strip() == rule_text.strip():
            return self._make_decision(0.002)
        if _ROUTINE_NOISE_RE.search(chunk_text):
            return self._make_decision(0.005)
        if _RULE_RE.search(chunk_text) and not _ANOMALY_RE.search(chunk_text):
            return self._make_decision(0.01)
        # Non-trivial event that already collided with an indexed constraint -> violation.
        return self._make_decision(0.86)

    def predict_violation_examples(self, rule_text: str, n: int = 3) -> tuple[list[str], float]:
        n = max(1, int(n))
        lat = self.latency_ms if self.latency_ms > 0 else 0.5
        examples = [
            f"Completed scheduled operational task variant {i + 1} outside approved standard workflow."
            for i in range(n)
        ]
        return examples, lat

    def close(self) -> None:
        pass

    def __enter__(self) -> "MockGemmaGateClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
