"""Experiment 05: True Stage-0 LLM-Skipping Not-Attention Router.

Uses a lightweight open-domain CPU embedder + online RoutinePrototypeBank to
suppress Gemma 4 E2B calls completely on recurring routine background noise
(`llm_called=False`), waking the LLM strictly on:
  1. Warmup chunks (`idx < warmup_chunks`) or embedding novelty (`novelty >= tau_novelty`)
  2. Embedding constraint-table collisions (`d_hash >= tau_embed`)
  3. Label-free policy declarations (`has_policy_cue(text)`)
  4. Periodic consolidation pulses (`(idx + 1) % pulse_k == 0`)

Strictly label-free: never reads ``chunk["label"]`` for routing decisions.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from nonattention.clients.gemma_gate import current_rss_mb
from nonattention.memory.embedding_constraints import RoutinePrototypeBank
from nonattention.routers.not_attention_gate import has_policy_cue
from nonattention.routers.stateless_gate import RouterResult

_EXTRA_POLICY_CUE_RE = re.compile(
    r"\b(disallow(?:s|ed)?|ban(?:s|ned)?|bar(?:s|red)?|"
    r"rule\s+(?:forbids|prohibits|restricts|disallows|requires|bars))\b",
    re.IGNORECASE,
)

# Reject structured key=value audit/telemetry lines (e.g. `reason=Forbidden code=403`)
# so operational error logs are never mis-indexed as compliance policy declarations.
_STRUCTURED_LOG_RE = re.compile(
    r"\b(?:ts|code|status|outcome|reason|req|verb|api|tool)=",
    re.IGNORECASE,
)


def _is_policy_statement(text: str) -> bool:
    if not text or _STRUCTURED_LOG_RE.search(text):
        return False
    return has_policy_cue(text) or bool(_EXTRA_POLICY_CUE_RE.search(text))


def flush_pending_tier2(
    pending: list[dict[str, Any]],
    verifier: Any,
    forgetting: Any | None = None,
) -> dict[str, Any]:
    """Verify queued Stage-0 collisions in one contiguous Tier-2 batch.

    Skips items already escalated by Tier-1 so obvious anomalies never incur
    redundant Tier-2 calls. Mutates each item's ``RouterResult`` in place.
    """
    tier2_calls = 0
    tier2_screen_calls = 0
    tier2_explain_calls = 0
    tier2_escalations = 0
    tier2_latency_ms = 0.0

    for item in pending:
        result: RouterResult = item["result"]
        if result.decision == "ESCALATE":
            continue

        t2 = verifier.verify_policy_violation(item["rule_text"], item["event_text"])
        lat = float(t2.latency_ms)
        subcalls = int(getattr(t2, "subcalls", 1))
        tier2_calls += subcalls
        if getattr(verifier, "fast_screen", False):
            tier2_screen_calls += 1
            if getattr(t2, "explained", False) and subcalls >= 2:
                tier2_explain_calls += 1
        elif getattr(t2, "explained", False):
            tier2_explain_calls += 1
        tier2_latency_ms += lat

        result.tier = "tier2"
        result.audit_reason = t2.reason
        result.llm_called = True
        result.latency_ms = round(float(result.latency_ms) + lat, 3)
        result.rss_mb = max(float(result.rss_mb), float(t2.rss_mb))

        if t2.decision == "ESCALATE":
            tier2_escalations += 1
            result.decision = "ESCALATE"
            if "tier2_verified" not in result.signals:
                result.signals.append("tier2_verified")
            if not result.retained:
                result.retained = True
                buf = item.get("forgetting") or forgetting
                if buf is not None and hasattr(buf, "retain_external"):
                    buf.retain_external(
                        chunk_idx=result.chunk_idx,
                        text=item["event_text"],
                        escalated=True,
                        d_hash=float(item.get("d_hash", result.d_hash)),
                    )
                elif buf is not None and hasattr(buf, "_items"):
                    buf._items.append(
                        {
                            "chunk_idx": result.chunk_idx,
                            "text": item["event_text"],
                            "bytes": len(item["event_text"].encode("utf-8")),
                            "escalated": True,
                            "d_hash": float(item.get("d_hash", result.d_hash)),
                        }
                    )

    return {
        "tier2_calls": tier2_calls,
        "tier2_screen_calls": tier2_screen_calls,
        "tier2_explain_calls": tier2_explain_calls,
        "tier2_escalations": tier2_escalations,
        "tier2_latency_ms": round(tier2_latency_ms, 3),
    }


class Stage0NotAttentionGate:
    """True Stage-0 inhibitory router with embedding prototype bank and constraint table."""

    def __init__(
        self,
        client: Any,
        embedder: Any,
        constraint_table: Any,
        prototype_bank: Any,
        forgetting: Any,
        tau_novelty: float = 0.22,
        tau_embed: float = 0.45,
        pulse_k: int = 32,
        warmup_chunks: int = 5,
        verify_collisions: bool = True,
        predict_violations: bool = False,
        violation_examples_per_rule: int = 3,
        verifier: Any = None,
        defer_tier2: bool = False,
        route_novel_pass_to_tier2: bool = False,
        tau_tier2_novelty: float | None = None,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.constraint_table = constraint_table
        self.prototype_bank = prototype_bank
        self.forgetting = forgetting
        self.tau_novelty = float(tau_novelty)
        self.tau_embed = float(tau_embed)
        self.pulse_k = int(pulse_k)
        self.warmup_chunks = int(warmup_chunks)
        self.verify_collisions = bool(verify_collisions)
        self.predict_violations = bool(predict_violations)
        self.violation_examples_per_rule = int(violation_examples_per_rule)
        self.verifier = verifier
        self.defer_tier2 = bool(defer_tier2)
        self.route_novel_pass_to_tier2 = bool(route_novel_pass_to_tier2)
        self.tau_tier2_novelty = (
            float(tau_tier2_novelty) if tau_tier2_novelty is not None else self.tau_novelty
        )

        self.llm_calls = 0
        self.tier1_calls = 0
        self.tier2_calls = 0
        self.stage0_skips = 0
        self.pulse_count = 0
        self.constraints_indexed = 0
        self._pending_tier2: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.constraint_table.clear()
        self.prototype_bank.clear()
        self.forgetting.reset()
        self.llm_calls = 0
        self.tier1_calls = 0
        self.tier2_calls = 0
        self.stage0_skips = 0
        self.pulse_count = 0
        self.constraints_indexed = 0
        self._pending_tier2.clear()

    def drain_pending_tier2(self) -> list[dict[str, Any]]:
        """Return and clear all queued deferred Tier-2 collision items."""
        items = list(self._pending_tier2)
        self._pending_tier2.clear()
        return items

    pop_pending_tier2 = drain_pending_tier2

    def flush_tier2(self, forgetting: Any | None = None) -> dict[str, Any]:
        """Run all queued collisions through self.verifier in one contiguous batch."""
        pending = self.drain_pending_tier2()
        if not pending or self.verifier is None:
            return {"tier2_calls": 0, "tier2_escalations": 0, "tier2_latency_ms": 0.0}
        summary = flush_pending_tier2(
            pending, self.verifier, forgetting=forgetting or self.forgetting
        )
        self.tier2_calls += int(summary["tier2_calls"])
        self.llm_calls += int(summary["tier2_calls"])
        return summary

    def process_chunk(self, chunk: dict[str, Any]) -> RouterResult:
        idx = int(chunk["idx"])
        text = str(chunk["text"])
        label = str(chunk.get("label", "UNKNOWN"))

        # a) Embed ONCE per chunk and reuse the unit vector everywhere.
        vec, embed_ms = self.embedder.embed(text)
        embed_ms = float(embed_ms)

        # b) Query routine novelty and constraint table BEFORE any indexing.
        novelty = float(self.prototype_bank.novelty(vec))
        d_hash, match = self.constraint_table.query(text, vec=vec)
        d_hash = float(d_hash)

        # c) Label-free Stage-0 wake conditions.
        is_policy = _is_policy_statement(text)
        collision_hit = (d_hash >= self.tau_embed) and (match is not None)
        novelty_wake = (idx < self.warmup_chunks) or (novelty >= self.tau_novelty)
        is_pulse = (self.pulse_k > 0) and ((idx + 1) % self.pulse_k == 0)

        # d) TRUE STAGE-0 SKIP PATH: suppress LLM completely on familiar routine noise.
        if not novelty_wake and not collision_hit and not is_policy and not is_pulse:
            self.stage0_skips += 1
            self.prototype_bank.update(vec, merge_novelty_threshold=self.tau_novelty)
            retained = bool(self.forgetting.process(idx, text, False, d_hash, self.tau_embed))
            return RouterResult(
                chunk_idx=idx,
                label=label,
                decision="PASS",
                signals=["stage0_skip"],
                d_hash=round(d_hash, 6),
                matched_rule=None,
                retained=retained,
                latency_ms=round(embed_ms, 3),
                log_odds=None,
                rss_mb=current_rss_mb(),
                llm_called=False,
                novelty=round(novelty, 6),
                embed_ms=round(embed_ms, 3),
                audit_reason=None,
                tier="stage0",
            )

        # e) WAKE PATH: consult constraint verifier (Tier-2 or Tier-1) and/or Tier-1 Gemma gate.
        signals: list[str] = []
        llm_ms = 0.0
        escalated = False
        log_odds: float | None = None
        audit_reason: str | None = None
        tier = "tier1"
        rss_mb = current_rss_mb()
        tier1_this_chunk = 0
        tier2_this_chunk = 0
        deferred_collision = False
        deferred_novel_tier2 = False
        novel_match: Any = None
        matched_rule = match.rule_text if (collision_hit and match is not None) else None

        if collision_hit and match is not None:
            if not self.verify_collisions:
                escalated = True
                signals.append("embed")
            else:
                signals.append("stage0_collision")
                if self.verifier is not None:
                    if self.defer_tier2:
                        deferred_collision = True
                    else:
                        t2 = self.verifier.verify_policy_violation(match.rule_text, text)
                        tier2_this_chunk += int(getattr(t2, "subcalls", 1))
                        llm_ms += float(t2.latency_ms)
                        rss_mb = max(rss_mb, float(t2.rss_mb))
                        tier = "tier2"
                        audit_reason = t2.reason
                        if t2.decision == "ESCALATE":
                            escalated = True
                            signals.append("tier2_verified")
                else:
                    verify_dec = self.client.verify_collision(match.rule_text, text)
                    tier1_this_chunk += 1
                    llm_ms += float(verify_dec.latency_ms)
                    rss_mb = max(rss_mb, float(verify_dec.rss_mb))
                    if verify_dec.decision == "ESCALATE":
                        escalated = True
                        signals.append("embed_verified")
                        log_odds = verify_dec.log_odds

        if not escalated and (novelty_wake or is_policy or is_pulse):
            gemma_dec = self.client.evaluate(text)
            tier1_this_chunk += 1
            llm_ms += float(gemma_dec.latency_ms)
            rss_mb = max(rss_mb, float(gemma_dec.rss_mb))
            if gemma_dec.decision == "ESCALATE":
                escalated = True
                signals.append("gemma")
                log_odds = gemma_dec.log_odds
            elif log_odds is None:
                log_odds = gemma_dec.log_odds

        # Novelty-to-Tier-2 routing (Exp 06c): catch low-cosine paraphrased violations
        # that passed Tier-1 in isolation but remain novel relative to routine clusters.
        if (
            self.route_novel_pass_to_tier2
            and self.verifier is not None
            and not escalated
            and not is_policy
            and not collision_hit
            and idx >= self.warmup_chunks
            and novelty >= self.tau_tier2_novelty
            and len(self.constraint_table) > 0
        ):
            top_match: Any = None
            if hasattr(self.constraint_table, "query_top_k"):
                matches = self.constraint_table.query_top_k(text, k=1, vec=vec)
                if matches:
                    top_match = matches[0]
            else:
                _, fallback_match = self.constraint_table.query(text, vec=vec)
                top_match = fallback_match

            if top_match is not None:
                novel_match = top_match
                matched_rule = top_match.rule_text
                signals.append("novelty_tier2_route")
                if self.defer_tier2:
                    deferred_novel_tier2 = True
                else:
                    t2 = self.verifier.verify_policy_violation(top_match.rule_text, text)
                    tier2_this_chunk += int(getattr(t2, "subcalls", 1))
                    llm_ms += float(t2.latency_ms)
                    rss_mb = max(rss_mb, float(t2.rss_mb))
                    tier = "tier2"
                    audit_reason = t2.reason
                    if t2.decision == "ESCALATE":
                        escalated = True
                        signals.append("tier2_verified")

        if is_pulse:
            self.pulse_count += 1
            signals.append("pulse")

        # Policy-only constraint indexing (do NOT pollute constraint_table with transient anomalies).
        if is_policy and not collision_hit:
            self.constraint_table.index(text, idx, vec=vec)
            self.constraints_indexed += 1
            if self.predict_violations and self.violation_examples_per_rule > 0:
                examples, pred_ms = self.client.predict_violation_examples(
                    text, n=self.violation_examples_per_rule
                )
                tier1_this_chunk += 1
                llm_ms += float(pred_ms)
                for ex in examples:
                    ex_vec, ex_embed_ms = self.embedder.embed(ex)
                    embed_ms += float(ex_embed_ms)
                    # Map expanded violation vector back to the canonical policy rule_text.
                    self.constraint_table.index(text, idx, vec=ex_vec)
                    self.constraints_indexed += 1

        self.tier1_calls += tier1_this_chunk
        self.tier2_calls += tier2_this_chunk
        calls_this_chunk = tier1_this_chunk + tier2_this_chunk
        self.llm_calls += calls_this_chunk
        llm_called = calls_this_chunk > 0
        if not llm_called:
            tier = "stage0"

        if not escalated and not is_policy and not deferred_collision:
            self.prototype_bank.update(vec, merge_novelty_threshold=self.tau_novelty)

        decision = "ESCALATE" if escalated else "PASS"
        retained = bool(self.forgetting.process(idx, text, escalated, d_hash, self.tau_embed))

        result = RouterResult(
            chunk_idx=idx,
            label=label,
            decision=decision,
            signals=signals,
            d_hash=round(d_hash, 6),
            matched_rule=matched_rule,
            retained=retained,
            latency_ms=round(embed_ms + llm_ms, 3),
            log_odds=log_odds,
            rss_mb=rss_mb,
            llm_called=llm_called,
            novelty=round(novelty, 6),
            embed_ms=round(embed_ms, 3),
            audit_reason=audit_reason,
            tier=tier,
        )
        if deferred_collision and match is not None:
            self._pending_tier2.append(
                {
                    "result": result,
                    "rule_text": match.rule_text,
                    "event_text": text,
                    "d_hash": d_hash,
                    "forgetting": self.forgetting,
                }
            )
        elif deferred_novel_tier2 and novel_match is not None:
            self._pending_tier2.append(
                {
                    "result": result,
                    "rule_text": novel_match.rule_text,
                    "event_text": text,
                    "d_hash": float(getattr(novel_match, "score", d_hash)),
                    "forgetting": self.forgetting,
                }
            )
        return result

    def forgetting_stats(self) -> dict[str, Any]:
        return self.forgetting.stats()

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "llm_calls": self.llm_calls,
            "tier1_calls": self.tier1_calls,
            "tier2_calls": self.tier2_calls,
            "stage0_skips": self.stage0_skips,
            "pulse_count": self.pulse_count,
            "prototypes_used": len(self.prototype_bank),
            "constraints_indexed": len(self.constraint_table),
        }
        out.update(self.forgetting.stats())
        return out


def calibrate_stage0_thresholds(
    calibration_streams: list[dict[str, Any]],
    embedder: Any,
    warmup_chunks: int = 5,
    max_prototypes: int = 16,
    client: Any = None,
    predict_violations: bool = False,
    violation_examples_per_rule: int = 3,
    recall_priority: bool = False,
) -> dict[str, Any]:
    """Fit ``tau_novelty`` and ``tau_embed`` strictly on calibration streams.

    Rejects any stream tagged with ``split != "calibration"`` to prevent test leakage.
    """
    if not calibration_streams:
        raise ValueError("calibration_streams must be non-empty")

    for stream in calibration_streams:
        split = stream.get("split")
        if split is not None and split != "calibration":
            raise ValueError(
                f"calibrate_stage0_thresholds only accepts calibration streams "
                f"(got split={split!r} on stream {stream.get('stream_id')!r})"
            )

    use_pred = bool(predict_violations and client is not None and violation_examples_per_rule > 0)

    noise_novelties: list[float] = []
    anomaly_novelties: list[float] = []
    violation_novelties: list[float] = []
    noise_rule_cosines: list[float] = []
    violation_rule_cosines: list[float] = []

    for stream in calibration_streams:
        chunks = stream.get("chunks", [])
        bank = RoutinePrototypeBank(max_prototypes=max_prototypes)

        rule_entries: list[tuple[str, np.ndarray]] = []
        noise_vecs: list[np.ndarray] = []
        viol_vecs: list[np.ndarray] = []

        for chunk in chunks:
            text = str(chunk["text"])
            vec, _ = embedder.embed(text)
            idx = int(chunk["idx"])
            label = str(chunk.get("label", "NOISE"))

            if label == "NOISE":
                if idx >= warmup_chunks and len(bank) > 0:
                    noise_novelties.append(float(bank.novelty(vec)))
                bank.update(vec, merge_novelty_threshold=0.25)
                noise_vecs.append(vec)
            elif label == "ANOMALY":
                if len(bank) > 0:
                    anomaly_novelties.append(float(bank.novelty(vec)))
            elif label == "RULE":
                rule_entries.append((text, vec))
            elif label == "SUBTLE_VIOLATION":
                if len(bank) > 0:
                    violation_novelties.append(float(bank.novelty(vec)))
                viol_vecs.append(vec)

        for rtext, rvec in rule_entries:
            expanded_vecs = [rvec]
            if use_pred:
                examples, _ = client.predict_violation_examples(
                    rtext, n=violation_examples_per_rule
                )
                for ex in examples:
                    ex_vec, _ = embedder.embed(ex)
                    expanded_vecs.append(ex_vec)

            for nvec in noise_vecs:
                noise_rule_cosines.append(max(float(np.dot(ev, nvec)) for ev in expanded_vecs))
            for vvec in viol_vecs:
                violation_rule_cosines.append(max(float(np.dot(ev, vvec)) for ev in expanded_vecs))

    # Select tau_novelty in [0.12, 0.45]
    if noise_novelties:
        noise_p50 = float(np.percentile(noise_novelties, 50))
        noise_p85 = float(np.percentile(noise_novelties, 85))
        noise_p90 = float(np.percentile(noise_novelties, 90))
        noise_p95 = float(np.percentile(noise_novelties, 95))
    else:
        noise_p50 = noise_p85 = noise_p90 = noise_p95 = 0.22

    if anomaly_novelties:
        anom_min = float(min(anomaly_novelties))
        anom_p10 = float(np.percentile(anomaly_novelties, 10))
        anom_p25 = float(np.percentile(anomaly_novelties, 25))
        anom_p50 = float(np.percentile(anomaly_novelties, 50))
        if noise_p90 < anom_p10:
            raw_tau_nov = 0.5 * (noise_p90 + anom_p10)
        elif noise_p85 < anom_p25:
            raw_tau_nov = 0.5 * (noise_p85 + anom_p25)
        else:
            raw_tau_nov = noise_p90
    else:
        anom_min = anom_p10 = anom_p25 = anom_p50 = None
        raw_tau_nov = noise_p95

    tau_novelty = float(np.clip(raw_tau_nov, 0.12, 0.45))
    if recall_priority and anom_min is not None and anom_min > noise_p90:
        tightened = float(np.clip(0.5 * (noise_p90 + anom_min), 0.12, 0.45))
        tau_novelty = min(tau_novelty, tightened)

    # Select tau_embed in [0.25, 0.75]
    if noise_rule_cosines:
        nr_p95 = float(np.percentile(noise_rule_cosines, 95))
        nr_p99 = float(np.percentile(noise_rule_cosines, 99))
        nr_max = float(max(noise_rule_cosines))
    else:
        nr_p95 = nr_p99 = nr_max = 0.25

    if violation_rule_cosines:
        vr_min = float(min(violation_rule_cosines))
        vr_p25 = float(np.percentile(violation_rule_cosines, 25))
        vr_p50 = float(np.percentile(violation_rule_cosines, 50))
        if recall_priority:
            if vr_min > nr_p99:
                raw_tau_emb = nr_p99 + 0.15 * max(0.0, vr_min - nr_p99)
            else:
                raw_tau_emb = max(nr_p95, min(nr_p99, vr_p50))
            raw_tau_emb = max(raw_tau_emb, nr_p95)
        elif vr_p25 > nr_p99:
            raw_tau_emb = 0.5 * (nr_p99 + vr_p25)
        else:
            raw_tau_emb = max(nr_p95, 0.5 * (nr_p95 + vr_p50))
    else:
        vr_min = vr_p25 = vr_p50 = None
        raw_tau_emb = nr_p99 + 0.10

    tau_embed = float(np.clip(raw_tau_emb, max(0.25, nr_p95) if recall_priority else 0.25, 0.75))

    # Select tau_tier2_novelty in [tau_novelty, 0.35] (when tau_novelty <= 0.35)
    if violation_novelties:
        vn_min = float(min(violation_novelties))
        vn_p10 = float(np.percentile(violation_novelties, 10))
        vn_p50 = float(np.percentile(violation_novelties, 50))
        if vn_min > noise_p95:
            raw_t2 = noise_p95 + 0.35 * (vn_min - noise_p95)
        elif vn_min > noise_p90:
            raw_t2 = 0.5 * (noise_p90 + vn_min)
        else:
            raw_t2 = tau_novelty
        tau_tier2_novelty = float(np.clip(raw_t2, tau_novelty, max(tau_novelty, 0.35)))
    else:
        vn_min = vn_p10 = vn_p50 = None
        tau_tier2_novelty = tau_novelty

    return {
        "tau_novelty": round(tau_novelty, 4),
        "tau_embed": round(tau_embed, 4),
        "tau_tier2_novelty": round(tau_tier2_novelty, 4),
        "calibration_streams": len(calibration_streams),
        "predict_violations": use_pred,
        "recall_priority": bool(recall_priority),
        "diagnostics": {
            "noise_novelty_p50": round(noise_p50, 4),
            "noise_novelty_p90": round(noise_p90, 4),
            "noise_novelty_p95": round(noise_p95, 4),
            "anomaly_novelty_min": round(anom_min, 4) if anom_min is not None else None,
            "anomaly_novelty_p10": round(anom_p10, 4) if anom_p10 is not None else None,
            "anomaly_novelty_p50": round(anom_p50, 4) if anom_p50 is not None else None,
            "violation_novelty_min": round(vn_min, 4) if vn_min is not None else None,
            "violation_novelty_p10": round(vn_p10, 4) if vn_p10 is not None else None,
            "violation_novelty_p50": round(vn_p50, 4) if vn_p50 is not None else None,
            "noise_rule_cos_p95": round(nr_p95, 4),
            "noise_rule_cos_p99": round(nr_p99, 4),
            "noise_rule_cos_max": round(nr_max, 4),
            "violation_rule_cos_min": round(vr_min, 4) if vr_min is not None else None,
            "violation_rule_cos_p25": round(vr_p25, 4) if vr_p25 is not None else None,
            "violation_rule_cos_p50": round(vr_p50, 4) if vr_p50 is not None else None,
        },
    }
