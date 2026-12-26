"""Local Gemma 4 E2B gate client package."""
from nonattention.clients.gemma_gate import (
    SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
    GateDecision,
    GemmaGateClient,
    MockGemmaGateClient,
    ModelNotFoundError,
    current_rss_mb,
    parse_decision_label,
    parse_token0_logprobs,
)

__all__ = [
    "SYSTEM_PROMPT",
    "VERIFY_SYSTEM_PROMPT",
    "GateDecision",
    "GemmaGateClient",
    "MockGemmaGateClient",
    "ModelNotFoundError",
    "current_rss_mb",
    "parse_decision_label",
    "parse_token0_logprobs",
]
