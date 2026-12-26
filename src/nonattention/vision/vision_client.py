"""Local Ollama vision client for gemma4:e2b (plan section 4C)."""
from __future__ import annotations

import base64
import math
import re
import time
from typing import Any

import httpx

PROMPT = (
    "Look at this camera frame. Reply with strictly one word: `PASS` if the scene "
    "is empty/normal, or `ALERT` if an object or person appeared/changed."
)

_ALERT_RE = re.compile(r"\bALERT\b")
_PASS_RE = re.compile(r"\bPASS\b")
_STRIP_CHARS = " \t\r\n`'\".,!?:;*"
_EPS = 1e-9


def _matches_token_target(token: str, target: str) -> bool:
    norm = token.strip(_STRIP_CHARS).upper()
    if not norm:
        return False
    return norm == target or (len(norm) >= 2 and target.startswith(norm))


def parse_token0_logprobs(data: dict[str, Any]) -> dict[str, float] | None:
    """Parse Token-0 top_logprobs from Ollama /api/generate into p_alert, p_pass, log_odds."""
    lp_list = data.get("logprobs")
    if not isinstance(lp_list, list) or not lp_list or not isinstance(lp_list[0], dict):
        return None
    entry = lp_list[0]
    candidates = entry.get("top_logprobs")
    if not isinstance(candidates, list) or not candidates:
        if "logprob" in entry:
            candidates = [{"token": entry.get("token", ""), "logprob": entry["logprob"]}]
        else:
            return None

    p_alert = 0.0
    p_pass = 0.0
    for c in candidates:
        if not isinstance(c, dict) or "logprob" not in c:
            continue
        tok = str(c.get("token", ""))
        prob = math.exp(float(c["logprob"]))
        if _matches_token_target(tok, "ALERT"):
            p_alert += prob
        elif _matches_token_target(tok, "PASS"):
            p_pass += prob

    log_odds = math.log((p_alert + _EPS) / (p_pass + _EPS))
    return {"p_alert": p_alert, "p_pass": p_pass, "log_odds": log_odds}


def parse_label(text: str) -> str:
    """Map raw model output to PASS / ALERT / UNKNOWN.

    Checks exact stripped token first, then searches ALERT before PASS so
    ambiguous multi-word responses fail-safe toward ALERT.
    """
    raw = (text or "").strip().upper()
    cleaned = raw.strip(" \t\r\n`'\".,!?:;*")
    if cleaned == "ALERT":
        return "ALERT"
    if cleaned == "PASS":
        return "PASS"
    if _ALERT_RE.search(raw):
        return "ALERT"
    if _PASS_RE.search(raw):
        return "PASS"
    return "UNKNOWN"


class ModelNotFoundError(RuntimeError):
    """Raised when the requested Ollama model is not pulled locally."""


class VisionClient:
    def __init__(
        self,
        model: str = "gemma4:e2b",
        host: str = "http://localhost:11434",
        timeout: float = 120,
        keep_alive: str = "10m",
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._client = httpx.Client(timeout=timeout)

    def ping(self) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            return self._client.get(f"{self.host}/api/tags", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self) -> bool:
        """Return True if self.model (or self.model:latest) is listed in /api/tags."""
        try:
            resp = self._client.get(f"{self.host}/api/tags", timeout=5)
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

    def classify(self, jpeg_bytes: bytes) -> tuple[str, float]:
        """Send one JPEG frame to Ollama /api/generate; return (label, latency_ms)."""
        payload = {
            "model": self.model,
            "prompt": PROMPT,
            "images": [base64.b64encode(jpeg_bytes).decode("ascii")],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0},
        }
        t0 = time.perf_counter()
        resp = self._client.post(f"{self.host}/api/generate", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{self.model}' not found in Ollama at {self.host}. "
                f"Run: ollama pull {self.model}"
            )
        resp.raise_for_status()
        return parse_label(resp.json().get("response", "")), latency_ms

    def classify_gut_logodds(
        self, jpeg_bytes: bytes, threshold: float = -2.5
    ) -> tuple[str, float, dict[str, Any]]:
        """Token-0 log-odds classification (skips multi-token CoT)."""
        payload = {
            "model": self.model,
            "prompt": PROMPT,
            "images": [base64.b64encode(jpeg_bytes).decode("ascii")],
            "stream": False,
            "logprobs": True,
            "top_logprobs": 10,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 1},
        }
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
        meta = parse_token0_logprobs(data)
        if meta is None:
            label = parse_label(data.get("response", ""))
            return label, latency_ms, {"p_alert": None, "p_pass": None, "log_odds": None}
        label = "ALERT" if meta["log_odds"] >= threshold else "PASS"
        return label, latency_ms, meta

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "VisionClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class MockVisionClient:
    """Deterministic stand-in: returns ALERT iff current_idx is in event_frames."""

    def __init__(self, event_frames=None, latency_ms: float = 0.0) -> None:
        self.model = "mock"
        self.event_frames = set(event_frames or [])
        self.latency_ms = float(latency_ms)
        self.current_idx: int | None = None

    def ping(self) -> bool:
        return True

    def has_model(self) -> bool:
        return True

    def classify(self, jpeg_bytes: bytes) -> tuple[str, float]:
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        label = "ALERT" if self.current_idx in self.event_frames else "PASS"
        return label, self.latency_ms

    def classify_gut_logodds(
        self, jpeg_bytes: bytes, threshold: float = -2.5
    ) -> tuple[str, float, dict[str, Any]]:
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        if self.current_idx in self.event_frames:
            p_alert, p_pass = 0.20, 0.80
        else:
            p_alert, p_pass = 0.002, 0.998
        log_odds = math.log((p_alert + _EPS) / (p_pass + _EPS))
        label = "ALERT" if log_odds >= threshold else "PASS"
        return label, self.latency_ms, {"p_alert": p_alert, "p_pass": p_pass, "log_odds": log_odds}

    def close(self) -> None:
        pass

    def __enter__(self) -> "MockVisionClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()
