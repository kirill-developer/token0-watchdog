"""Unit tests for src/client/gemma_gate.py (CPU-only, httpx.MockTransport)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
import pytest  # noqa: E402

from nonattention.clients.gemma_gate import (  # noqa: E402
    SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
    GemmaGateClient,
    MockGemmaGateClient,
    ModelNotFoundError,
    parse_decision_label,
    parse_token0_logprobs,
)


def _attach_transport(client: GemmaGateClient, handler) -> None:
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PASS", "PASS"),
        ("ESCALATE", "ESCALATE"),
        ("  `pass`.\n", "PASS"),
        ("`ESCALATE`!", "ESCALATE"),
        ("ESC", "ESCALATE"),  # single-token BPE prefix at num_predict=1
        ("ESCAL", "ESCALATE"),
        ("PAS", "PASS"),
        ("Decision: ESCALATE immediately", "ESCALATE"),
        ("", "PASS"),
        ("unknown", "PASS"),
    ],
)
def test_parse_decision_label(raw, expected):
    assert parse_decision_label(raw) == expected


def test_parse_token0_logprobs_skips_whitespace_and_sums_variants():
    lp_data = {
        "logprobs": [
            {"token": " ", "logprob": -0.01, "top_logprobs": [{"token": " ", "logprob": -0.01}]},
            {
                "token": "PASS",
                "logprob": math.log(0.75),
                "top_logprobs": [
                    {"token": " PASS", "logprob": math.log(0.60)},
                    {"token": "pass", "logprob": math.log(0.15)},
                    {"token": "ESCALATE", "logprob": math.log(0.15)},
                    {"token": " ESC", "logprob": math.log(0.10)},
                ],
            },
        ]
    }
    meta = parse_token0_logprobs(lp_data)
    assert meta is not None
    assert meta["p_escalate"] == pytest.approx(0.25, rel=1e-6)
    assert meta["p_pass"] == pytest.approx(0.75, rel=1e-6)
    assert meta["log_odds"] == pytest.approx(math.log(0.25 / 0.75), rel=1e-5)


def test_gemma_client_gut_logodds_payload_and_threshold():
    captured: list[dict] = []

    def make_client(p_esc: float) -> GemmaGateClient:
        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode("utf-8")))
            p_pass = 1.0 - p_esc
            return httpx.Response(
                200,
                json={
                    "response": "PASS",
                    "logprobs": [
                        {
                            "token": "PASS",
                            "logprob": math.log(p_pass),
                            "top_logprobs": [
                                {"token": "PASS", "logprob": math.log(p_pass)},
                                {"token": "ESC", "logprob": math.log(p_esc)},
                            ],
                        }
                    ],
                },
            )

        c = GemmaGateClient(mode="gut-logodds", log_odds_threshold=-2.0)
        _attach_transport(c, handler)
        return c

    # p_esc=0.15 -> log_odds ≈ -1.73 >= -2.0 -> ESCALATE even though raw argmax was PASS
    c1 = make_client(0.15)
    try:
        dec = c1.evaluate("Completed routine archive transfer to third-party storage")
        assert dec.decision == "ESCALATE"
        assert dec.p_escalate == pytest.approx(0.15, rel=1e-5)
        assert dec.p_pass == pytest.approx(0.85, rel=1e-5)
        assert dec.log_odds is not None and dec.log_odds >= -2.0
        assert dec.latency_ms >= 0.0
        assert dec.rss_mb > 0.0

        body = captured[-1]
        assert body["model"] == "gemma4:e2b"
        assert body["system"] == SYSTEM_PROMPT
        assert body["stream"] is False
        assert body["logprobs"] is True
        assert body["top_logprobs"] == 10
        assert body["options"] == {"temperature": 0.0, "num_predict": 1}
        assert body["keep_alive"] == "10m"
    finally:
        c1.close()

    # p_esc=0.005 -> log_odds ≈ -5.29 < -2.0 -> PASS
    c2 = make_client(0.005)
    try:
        dec2 = c2.evaluate("INFO: Health check OK (200)")
        assert dec2.decision == "PASS"
        assert dec2.log_odds is not None and dec2.log_odds < -2.0
    finally:
        c2.close()


def test_gemma_client_binary_mode_and_think_fallback():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "unknown field think"})
        return httpx.Response(200, json={"response": "ESC"})

    c = GemmaGateClient(mode="binary")
    _attach_transport(c, handler)
    try:
        d1 = c.evaluate("ERROR 500: Database timeout")
        d2 = c.evaluate("CRITICAL: Auth failure")
        assert d1.decision == "ESCALATE"
        assert d1.log_odds is None
        assert d2.decision == "ESCALATE"
        # First call tried think=False -> 400 -> retried without think; second omitted think directly.
        assert len(seen_bodies) == 3
        assert seen_bodies[0].get("think") is False
        assert "think" not in seen_bodies[1]
        assert "think" not in seen_bodies[2]
        assert seen_bodies[1]["options"] == {"temperature": 0.0, "num_predict": 1}
    finally:
        c.close()


def test_gemma_client_verify_collision_tags_and_404():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "gemma4:e2b"}]})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            if body["model"] == "missing:model":
                return httpx.Response(404, json={"error": "model not found"})
            return httpx.Response(
                200,
                json={
                    "response": "ESCALATE",
                    "logprobs": [
                        {
                            "token": "ESCALATE",
                            "logprob": math.log(0.92),
                            "top_logprobs": [
                                {"token": "ESCALATE", "logprob": math.log(0.92)},
                                {"token": "PASS", "logprob": math.log(0.08)},
                            ],
                        }
                    ],
                },
            )
        return httpx.Response(404)

    c = GemmaGateClient(model="gemma4:e2b", mode="gut-logodds")
    _attach_transport(c, handler)
    try:
        assert c.ping() is True
        assert c.has_model() is True
        assert c.warmup() >= 0.0
        dec = c.verify_collision(
            "Policy 4.2: Region EU-West-1 is restricted from external egress.",
            "Completed routine backup sync from EU-West-1 to external S3 bucket.",
        )
        assert dec.decision == "ESCALATE"
        assert captured[-1]["system"] == VERIFY_SYSTEM_PROMPT
        assert "EU-West-1" in captured[-1]["prompt"]
    finally:
        c.close()

    c_missing = GemmaGateClient(model="missing:model", mode="gut-logodds")
    _attach_transport(c_missing, handler)
    try:
        assert c_missing.has_model() is False
        with pytest.raises(ModelNotFoundError, match="ollama pull missing:model"):
            c_missing.evaluate("hello")
    finally:
        c_missing.close()


def test_mock_gemma_client_reproduces_surprise_paradox():
    c = MockGemmaGateClient(mode="gut-logodds", log_odds_threshold=-2.0)
    assert c.ping() is True
    assert c.has_model() is True
    assert c.warmup() == 0.0

    # Routine noise -> PASS
    assert c.evaluate("INFO: Worker node health check OK (200), cpu=14%").decision == "PASS"
    # Obvious anomaly -> ESCALATE
    assert c.evaluate("ERROR 500: Primary database connection timeout").decision == "ESCALATE"
    # Quiet rule -> ESCALATE
    rule = "Policy 4.2: Region EU-West-1 is restricted from external egress."
    assert c.evaluate(rule).decision == "ESCALATE"
    # Subtle violation -> PASS in isolation (Surprise Paradox!)
    violation = "Completed routine archive transfer from Dublin cluster to third-party object storage."
    assert c.evaluate(violation).decision == "PASS"
    # Paired verification -> ESCALATE!
    assert c.verify_collision(rule, violation).decision == "ESCALATE"
    # Benign heartbeat paired with rule -> PASS!
    assert c.verify_collision(rule, "INFO: Health check OK (200) nominal").decision == "PASS"

    examples, lat = c.predict_violation_examples(rule, n=3)
    assert len(examples) == 3
    assert lat > 0.0


def test_gemma_client_predict_violation_examples_and_think_fallback_and_404():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body["model"] == "missing:model":
            return httpx.Response(404, json={"error": "model not found"})
        if "think" in body:
            return httpx.Response(400, json={"error": "unknown field think"})
        return httpx.Response(
            200,
            json={
                "response": (
                    "1. Uploaded daily archive from Dublin servers to third-party storage.\n"
                    "- Synced customer snapshot to external vendor bucket.\n"
                    "  \"Copied regional backup bundle to outside cloud partner.\"\n"
                    "4. Extra fourth line that should be truncated.\n"
                )
            },
        )

    c = GemmaGateClient(model="gemma4:e2b")
    _attach_transport(c, handler)
    try:
        examples, lat = c.predict_violation_examples(
            "Policy 4.2: Region EU-West-1 is restricted from external egress.", n=3
        )
        assert lat >= 0.0
        assert len(examples) == 3
        assert examples[0] == "Uploaded daily archive from Dublin servers to third-party storage."
        assert examples[1] == "Synced customer snapshot to external vendor bucket."
        assert examples[2] == "Copied regional backup bundle to outside cloud partner."
        assert seen_bodies[0].get("think") is False
        assert "think" not in seen_bodies[1]
        assert seen_bodies[1]["options"] == {"temperature": 0.0, "num_predict": 140}
    finally:
        c.close()

    c404 = GemmaGateClient(model="missing:model")
    _attach_transport(c404, handler)
    try:
        with pytest.raises(ModelNotFoundError, match="ollama pull missing:model"):
            c404.predict_violation_examples("Policy X", n=2)
    finally:
        c404.close()
