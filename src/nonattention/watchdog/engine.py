"""Deployable VPC Compliance Watchdog Engine (3-Tier Multi-Policy Cascade).

Streams normalized enterprise audit events (AWS CloudTrail, Kubernetes Audit,
AI-Agent tool traces, JSONL, or plain text) against N simultaneous compliance
policies using:
  - Stage 0: CPU embedding (`all-minilm`) + online RoutinePrototypeBank +
    EmbeddingConstraintTable (skips ~75-85% of recurring routine noise with 0 LLM calls).
  - Tier 1: Fast local 2B gate (`gemma4:e2b`) on novel wakes / periodic pulses.
  - Tier 2: Batched Multi-Policy single-pass screening (`gemma4:e4b`) evaluating
    up to ``top_k_policies`` candidate rules in 1 Token-0 screen + explain-on-escalate,
    emitting structured CISO-ready compliance alerts.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Any, Iterable

import httpx

from nonattention.memory.embedding_constraints import EmbeddingConstraintTable, RoutinePrototypeBank
from nonattention.watchdog.log_ingest import IngestedEvent
from nonattention.watchdog.policy_loader import PolicyRule


class ComplianceWatchdog:
    """Multi-policy 3-tier inhibitory compliance watchdog."""

    def __init__(
        self,
        policies: list[PolicyRule],
        client: Any,
        embedder: Any,
        verifier: Any,
        tau_novelty: float = 0.16,
        tau_tier2_novelty: float = 0.20,
        tau_embed: float = 0.25,
        top_k_policies: int = 3,
        batch_size: int = 32,
        warmup_events: int = 8,
        pulse_k: int = 32,
        violation_examples: int = 0,
        max_prototypes: int = 24,
    ) -> None:
        self.policies = [p for p in policies if p.enabled]
        self.client = client
        self.embedder = embedder
        self.verifier = verifier
        self.tau_novelty = float(tau_novelty)
        self.tau_tier2_novelty = float(tau_tier2_novelty)
        self.tau_embed = float(tau_embed)
        self.top_k_policies = max(1, int(top_k_policies))
        self.batch_size = max(0, int(batch_size))
        self.warmup_events = max(0, int(warmup_events))
        self.pulse_k = max(0, int(pulse_k))
        self.violation_examples = max(0, int(violation_examples))
        self.max_prototypes = max(1, int(max_prototypes))

        self.constraint_table = EmbeddingConstraintTable(
            embedder=embedder, threshold=self.tau_embed
        )
        self.prototype_bank = RoutinePrototypeBank(max_prototypes=self.max_prototypes)
        self._policy_by_id: dict[str, PolicyRule] = {}
        self._policy_by_rule: dict[str, PolicyRule] = {}

        self.events_processed = 0
        self.stage0_skips = 0
        self.tier1_calls = 0
        self.pulse_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tier2_latency_by_event: dict[str, float] = {}
        self._tier2_screen_start = int(getattr(verifier, "screen_calls", 0))
        self._tier2_explain_start = int(getattr(verifier, "explain_calls", 0))
        self._total_latency_ms = 0.0
        self._elapsed_sec = 0.0
        self._pending: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []

        self._index_policies()

    def _index_policies(self) -> None:
        for idx, pol in enumerate(self.policies):
            self._policy_by_id[pol.id] = pol
            self._policy_by_rule[pol.rule] = pol
            vec, _ = self.embedder.embed(pol.rule)
            self.constraint_table.index(pol.rule, chunk_idx=idx, vec=vec, constraint_id=pol.id)
            if self.violation_examples > 0 and hasattr(self.client, "predict_violation_examples"):
                examples, _ = self.client.predict_violation_examples(
                    pol.rule, n=self.violation_examples
                )
                self.tier1_calls += 1
                for ex_i, ex in enumerate(examples):
                    ex_vec, _ = self.embedder.embed(ex)
                    self.constraint_table.index(
                        pol.rule,
                        chunk_idx=idx,
                        vec=ex_vec,
                        constraint_id=f"{pol.id}_ex{ex_i}",
                    )

    def _select_candidates(
        self, event: IngestedEvent, vec: Any
    ) -> list[tuple[PolicyRule, float]]:
        if not self.policies or len(self.constraint_table) == 0:
            return []
        pool_k = max(len(self.policies), self.top_k_policies)
        matches = self.constraint_table.query_top_k(event.normalized_text, k=pool_k, vec=vec)
        if not matches:
            return []

        domain_matched: list[tuple[PolicyRule, float]] = []
        all_mapped: list[tuple[PolicyRule, float]] = []
        for m in matches:
            pol = self._policy_by_rule.get(m.rule_text)
            if pol is None:
                continue
            all_mapped.append((pol, float(m.score)))
            if not pol.domains or event.source_format in pol.domains:
                domain_matched.append((pol, float(m.score)))

        if domain_matched:
            return domain_matched[: self.top_k_policies]
        return all_mapped[: self.top_k_policies]

    def _emit_alert(
        self,
        *,
        event: IngestedEvent,
        policy: PolicyRule | None,
        tier: str,
        signals: list[str],
        novelty: float,
        rule_similarity: float,
        audit_reason: str,
    ) -> dict[str, Any]:
        alert = {
            "alert_id": f"ALT-{len(self.alerts) + 1:04d}",
            "timestamp": event.timestamp,
            "policy_id": policy.id if policy is not None else None,
            "policy_name": policy.name if policy is not None else "Operational Anomaly",
            "severity": policy.severity if policy is not None else "medium",
            "owner": policy.owner if policy is not None else "secops@local",
            "event_id": event.event_id,
            "source_format": event.source_format,
            "decision": "ESCALATE",
            "tier": tier,
            "signals": list(signals),
            "novelty": round(float(novelty), 4),
            "rule_similarity": round(float(rule_similarity), 4),
            "audit_reason": audit_reason,
            "event_summary": event.normalized_text,
            "raw_event": event.raw_event,
        }
        self.alerts.append(alert)
        return alert

    def process_event(self, event: IngestedEvent) -> dict[str, Any]:
        """Process a single normalized event through Stage-0 and Tier-1 (queueing Tier-2)."""
        ev_idx = self.events_processed
        self.events_processed += 1

        vec, embed_ms = self.embedder.embed(event.normalized_text)
        embed_ms = float(embed_ms)
        novelty = float(self.prototype_bank.novelty(vec))
        candidates = self._select_candidates(event, vec)
        best_sim = candidates[0][1] if candidates else 0.0

        collision_hit = best_sim >= self.tau_embed and bool(candidates)
        novelty_wake = (ev_idx < self.warmup_events) or (novelty >= self.tau_novelty)
        is_pulse = (self.pulse_k > 0) and ((ev_idx + 1) % self.pulse_k == 0)

        # Stage-0 fast skip path: 0 LLM calls on familiar routine events.
        if not novelty_wake and not collision_hit and not is_pulse:
            self.stage0_skips += 1
            self.prototype_bank.update(vec, merge_novelty_threshold=self.tau_novelty)
            self._total_latency_ms += embed_ms
            return {
                "event_id": event.event_id,
                "decision": "PASS",
                "tier": "stage0",
                "signals": ["stage0_skip"],
                "novelty": round(novelty, 4),
                "rule_similarity": round(best_sim, 4),
                "latency_ms": round(embed_ms, 3),
            }

        signals: list[str] = []
        llm_ms = 0.0
        tier1_escalated = False
        if collision_hit:
            signals.append("stage0_collision")

        if novelty_wake or is_pulse:
            t1_dec = self.client.evaluate(event.normalized_text)
            self.tier1_calls += 1
            self.prompt_tokens += int(getattr(t1_dec, "prompt_tokens", 0))
            self.completion_tokens += int(getattr(t1_dec, "completion_tokens", 0))
            llm_ms += float(t1_dec.latency_ms)
            if t1_dec.decision == "ESCALATE":
                tier1_escalated = True
                signals.append("gemma")

        if is_pulse:
            self.pulse_count += 1
            signals.append("pulse")

        queued_for_tier2 = False
        if tier1_escalated:
            self._emit_alert(
                event=event,
                policy=None,
                tier="tier1",
                signals=signals,
                novelty=novelty,
                rule_similarity=best_sim,
                audit_reason="Operational anomaly flagged by Tier-1 gate.",
            )
        elif candidates and (
            collision_hit
            or (ev_idx >= self.warmup_events and novelty >= self.tau_tier2_novelty)
        ):
            if not collision_hit:
                signals.append("novelty_tier2_route")
            self._pending.append(
                {
                    "event": event,
                    "candidates": candidates,
                    "signals": list(signals),
                    "novelty": novelty,
                    "best_sim": best_sim,
                }
            )
            queued_for_tier2 = True

        # Learn routine bursts into prototype bank (skip only confirmed escalations & direct collisions).
        if not tier1_escalated and not collision_hit:
            self.prototype_bank.update(vec, merge_novelty_threshold=self.tau_novelty)

        total_ms = embed_ms + llm_ms
        self._total_latency_ms += total_ms

        if self.batch_size > 0 and len(self._pending) >= self.batch_size:
            self.flush()

        return {
            "event_id": event.event_id,
            "decision": "ESCALATE" if tier1_escalated else "PASS",
            "tier": "tier1" if (novelty_wake or is_pulse) else "stage0",
            "signals": signals,
            "queued_for_tier2": queued_for_tier2,
            "novelty": round(novelty, 4),
            "rule_similarity": round(best_sim, 4),
            "latency_ms": round(total_ms, 3),
        }

    def flush(self, progress_cb: Any = None) -> int:
        """Verify all queued events in one contiguous Multi-Policy Tier-2 batch."""
        if not self._pending:
            return 0
        batch = list(self._pending)
        self._pending.clear()
        total = len(batch)

        escalations = 0
        for i, item in enumerate(batch, 1):
            event: IngestedEvent = item["event"]
            candidates: list[tuple[PolicyRule, float]] = item["candidates"]
            signals: list[str] = list(item["signals"])
            novelty: float = float(item["novelty"])
            best_sim: float = float(item["best_sim"])

            cand_pairs = [(pol.id, pol.rule) for pol, _ in candidates]
            dec = self.verifier.verify_multi_policy(cand_pairs, event.normalized_text)
            dec_lat = float(dec.latency_ms)
            self._total_latency_ms += dec_lat
            self.prompt_tokens += int(getattr(dec, "prompt_tokens", 0))
            self.completion_tokens += int(getattr(dec, "completion_tokens", 0))
            self.tier2_latency_by_event[event.event_id] = (
                self.tier2_latency_by_event.get(event.event_id, 0.0) + dec_lat
            )
            if progress_cb is not None and (i % 25 == 0 or i == total):
                progress_cb("tier2", i, total)

            if dec.decision == "ESCALATE":
                escalations += 1
                signals.append("tier2_verified")
                matched_pol = (
                    self._policy_by_id.get(dec.matched_policy_id)
                    if dec.matched_policy_id
                    else None
                ) or candidates[0][0]
                matched_sim = next(
                    (sim for pol, sim in candidates if pol.id == matched_pol.id), best_sim
                )
                self._emit_alert(
                    event=event,
                    policy=matched_pol,
                    tier="tier2",
                    signals=signals,
                    novelty=novelty,
                    rule_similarity=matched_sim,
                    audit_reason=dec.reason,
                )
        return escalations

    def run(self, events: Iterable[IngestedEvent]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Stream all events, flush remaining Tier-2 items, and return (summary, alerts)."""
        t0 = time.perf_counter()
        for event in events:
            self.process_event(event)
        self.flush()
        self._elapsed_sec = time.perf_counter() - t0
        return self.summary(), list(self.alerts)

    def summary(self) -> dict[str, Any]:
        screen_calls = max(
            0, int(getattr(self.verifier, "screen_calls", 0)) - self._tier2_screen_start
        )
        explain_calls = max(
            0, int(getattr(self.verifier, "explain_calls", 0)) - self._tier2_explain_start
        )
        skip_pct = (
            (self.stage0_skips / self.events_processed * 100.0)
            if self.events_processed
            else 0.0
        )
        avg_lat = (
            (self._total_latency_ms / self.events_processed)
            if self.events_processed
            else 0.0
        )
        sev_counts = Counter(a["severity"] for a in self.alerts)
        pol_counts = Counter(a["policy_id"] for a in self.alerts if a["policy_id"])
        policy_alerts_total = sum(1 for a in self.alerts if a["policy_id"] is not None)

        return {
            "events_processed": self.events_processed,
            "policies_loaded": len(self.policies),
            "stage0_skips": self.stage0_skips,
            "stage0_skip_pct": round(skip_pct, 2),
            "tier1_calls": self.tier1_calls,
            "tier2_screen_calls": screen_calls,
            "tier2_explain_calls": explain_calls,
            "alerts_total": len(self.alerts),
            "policy_alerts_total": policy_alerts_total,
            "alerts_by_severity": dict(sorted(sev_counts.items())),
            "alerts_by_policy": dict(sorted(pol_counts.items())),
            "elapsed_sec": round(self._elapsed_sec, 3),
            "avg_latency_ms": round(avg_lat, 2),
        }


def render_markdown_report(summary: dict[str, Any], alerts: list[dict[str, Any]]) -> str:
    """Render a clean CISO-ready Markdown compliance audit report."""
    lines = [
        "# Compliance Watchdog Audit Report",
        "",
        "## Run Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| **Events Processed** | {summary['events_processed']} |",
        f"| **Active Policies** | {summary.get('policies_loaded', 'n/a')} |",
        f"| **Stage-0 Routine Skips** | {summary['stage0_skips']} ({summary['stage0_skip_pct']:.1f}%) |",
        f"| **Tier-1 Calls (2B Gate)** | {summary['tier1_calls']} |",
        f"| **Tier-2 Fast Screens (4B)** | {summary['tier2_screen_calls']} |",
        f"| **Tier-2 Explanations (4B)** | {summary['tier2_explain_calls']} |",
        f"| **Total Alerts** | {summary['alerts_total']} (Policy Violations: {summary['policy_alerts_total']}) |",
        f"| **Elapsed Time** | {summary['elapsed_sec']:.2f} s ({summary['avg_latency_ms']:.1f} ms/event) |",
        "",
    ]

    policy_alerts = [a for a in alerts if a.get("policy_id")]
    if policy_alerts:
        lines += [
            "## Policy Violation Alerts",
            "",
            "| Alert ID | Severity | Policy ID | Format | Event ID | Owner | Audit Reason |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for a in policy_alerts:
            reason = str(a["audit_reason"]).replace("|", "\\|")
            lines.append(
                f"| `{a['alert_id']}` | **{str(a['severity']).upper()}** | "
                f"`{a['policy_id']}` | `{a['source_format']}` | `{a['event_id']}` | "
                f"{a['owner']} | {reason} |"
            )
        lines.append("")
    else:
        lines += ["## Policy Violation Alerts", "", "_No policy violations detected._", ""]

    op_alerts = [a for a in alerts if not a.get("policy_id")]
    if op_alerts:
        lines += [
            f"## Operational Anomalies (Tier-1: {len(op_alerts)})",
            "",
            "| Alert ID | Format | Event ID | Summary |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for a in op_alerts[:20]:
            ev_sum = str(a["event_summary"])[:100].replace("|", "\\|")
            lines.append(
                f"| `{a['alert_id']}` | `{a['source_format']}` | `{a['event_id']}` | `{ev_sum}` |"
            )
        if len(op_alerts) > 20:
            lines.append(f"\n_...and {len(op_alerts) - 20} additional operational anomalies._")
        lines.append("")

    return "\n".join(lines)


def deliver_webhook(
    webhook_url: str,
    alerts: list[dict[str, Any]],
    http_client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """POST structured alerts JSON to a SIEM / Slack / SOAR webhook endpoint."""
    payload = {
        "source": "non-attention-watchdog",
        "alerts_count": len(alerts),
        "alerts": alerts,
    }
    own_client = http_client is None
    client = http_client if http_client is not None else httpx.Client(timeout=timeout)
    try:
        resp = client.post(webhook_url, json=payload)
        resp.raise_for_status()
        return {
            "delivered": True,
            "status_code": resp.status_code,
            "alerts_sent": len(alerts),
        }
    finally:
        if own_client:
            client.close()
