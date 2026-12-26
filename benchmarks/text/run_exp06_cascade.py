#!/usr/bin/env python3
"""Experiment 06: 3-Tier Enterprise Audit Cascade (Stage-0 -> Tier-1 2B -> Tier-2 Verifier).

Evaluates Stateless Tier-1 vs. 3-Tier Non-Attention Cascade on strictly held-out
enterprise audit streams (`cloudtrail`, `k8s_audit`, `agent_traces`), reporting
Stage-0 collision funnel recall, end-to-end unseen paraphrase recall (overall and
per-domain), Tier-1 vs. Tier-2 call counts, compliance audit alerts, missed-violation
diagnostics, and Apple M1 power telemetry when merged.

Usage:
    python3 -m benchmarks.text.run_exp06_cascade --mock --limit-test-streams 6
    python3 src/eval/run_exp06_cascade.py --calibrate-only --out results/exp06/calibration.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from benchmarks.text.metrics import aggregate_metrics, load_streams  # noqa: E402


def split_streams(streams: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "calibration": [s for s in streams if s.get("split") == "calibration"],
        "test": [s for s in streams if s.get("split") == "test"],
    }


def _build_client(args: argparse.Namespace):
    from nonattention.clients.gemma_gate import GemmaGateClient, MockGemmaGateClient

    if args.mock:
        return MockGemmaGateClient()
    return GemmaGateClient(
        model=args.model,
        host=args.host,
        timeout=args.timeout,
        mode=args.mode,
        log_odds_threshold=args.log_odds_threshold,
    )


def _build_embedder(args: argparse.Namespace):
    from nonattention.memory.embedding_constraints import MockEmbedder, OllamaEmbedder

    if args.mock:
        return MockEmbedder()
    return OllamaEmbedder(
        model=args.embed_model,
        host=args.host,
        timeout=min(args.timeout, 60.0),
    )


def _build_verifier(args: argparse.Namespace):
    from nonattention.clients.tier2_verifier import MockTier2PolicyVerifier, Tier2PolicyVerifier

    if args.mock:
        return MockTier2PolicyVerifier(
            fast_screen=args.tier2_fast_screen,
            log_odds_threshold=args.tier2_log_odds_threshold,
        )
    return Tier2PolicyVerifier(
        model=args.verifier_model,
        host=args.host,
        timeout=args.timeout,
        allow_thinking=args.verifier_think,
        fast_screen=args.tier2_fast_screen,
        log_odds_threshold=args.tier2_log_odds_threshold,
    )


def _check_all_models(client: Any, embedder: Any, verifier: Any, args: argparse.Namespace) -> int:
    if not client.ping():
        print(
            f"ERROR: Ollama not reachable at {args.host} "
            f"(run `ollama serve`, `ollama pull {args.model}`, "
            f"`ollama pull {args.embed_model}`, and `ollama pull {args.verifier_model}`)",
            file=sys.stderr,
        )
        return 2
    if not client.has_model():
        print(f"ERROR: Tier-1 model `{args.model}` not found (run `ollama pull {args.model}`)", file=sys.stderr)
        return 3
    if not embedder.has_model():
        print(f"ERROR: Embed model `{args.embed_model}` not found (run `ollama pull {args.embed_model}`)", file=sys.stderr)
        return 3
    if not verifier.has_model():
        print(f"ERROR: Tier-2 verifier `{args.verifier_model}` not found (run `ollama pull {args.verifier_model}`)", file=sys.stderr)
        return 3
    return 0


def _per_domain_funnel(
    records: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    by_dom: Dict[str, Dict[str, int]] = {}
    for rec in records:
        dom = str(rec["stream"].get("domain", "unknown"))
        d = by_dom.setdefault(
            dom,
            {"streams": 0, "subtle_total": 0, "stage0_caught": 0, "stage0_funnel_caught": 0, "e2e_caught": 0},
        )
        d["streams"] += 1
        for r in rec["results"]:
            if str(r.label).upper() == "SUBTLE_VIOLATION":
                d["subtle_total"] += 1
                sigs = set(r.signals or [])
                if "stage0_collision" in sigs:
                    d["stage0_caught"] += 1
                if "stage0_collision" in sigs or "novelty_tier2_route" in sigs:
                    d["stage0_funnel_caught"] += 1
                if str(r.decision).upper() == "ESCALATE":
                    d["e2e_caught"] += 1
    out: Dict[str, Dict[str, Any]] = {}
    for dom in sorted(by_dom.keys()):
        d = by_dom[dom]
        tot = d["subtle_total"]
        out[dom] = {
            "streams": d["streams"],
            "subtle_total": tot,
            "stage0_caught": d["stage0_caught"],
            "stage0_funnel_caught": d["stage0_funnel_caught"],
            "e2e_caught": d["e2e_caught"],
            "stage0_collision_recall_pct": round(100.0 * d["stage0_caught"] / tot, 2) if tot else 0.0,
            "stage0_funnel_recall_pct": round(100.0 * d["stage0_funnel_caught"] / tot, 2) if tot else 0.0,
            "unseen_paraphrase_recall_pct": round(100.0 * d["e2e_caught"] / tot, 2) if tot else 0.0,
        }
    return out


def evaluate_stateless_arm(
    test_streams: List[Dict[str, Any]],
    client: Any,
    verbose: bool = True,
) -> Dict[str, Any]:
    from nonattention.routers.stateless_gate import StatelessGate

    gate = StatelessGate(client)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, stream in enumerate(test_streams):
        gate.reset()
        results = [gate.process_chunk(c) for c in stream.get("chunks", [])]
        records.append({"stream": stream, "results": results, "forgetting_stats": None})
        if verbose and ((idx + 1) % 6 == 0 or idx + 1 == len(test_streams)):
            print(f"[exp06:stateless] {idx + 1}/{len(test_streams)} test streams", file=sys.stderr, flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    m = aggregate_metrics(records)
    chunks = m["chunks_evaluated"]
    per_dom = _per_domain_funnel(records)
    m.update(
        {
            "total_llm_calls": chunks,
            "tier1_calls": chunks,
            "tier2_calls": 0,
            "stage0_skips": 0,
            "llm_calls_skipped_pct": 0.0,
            "stage0_collision_recall_pct": 0.0,
            "stage0_funnel_recall_pct": 0.0,
            "unseen_paraphrase_recall_pct": m["subtle_violation_recall_paraphrased_pct"],
            "avg_embed_ms": 0.0,
            "wall_clock_sec": elapsed,
            "elapsed_sec": elapsed,
            "per_domain": per_dom,
        }
    )
    return m


def evaluate_cascade_arm(
    test_streams: List[Dict[str, Any]],
    client: Any,
    embedder: Any,
    verifier: Any,
    tau_novelty: float,
    tau_embed: float,
    pulse_k: int = 32,
    warmup_chunks: int = 5,
    max_prototypes: int = 16,
    violation_examples: int = 5,
    verify_collisions: bool = True,
    batch_tier2: bool = True,
    route_novel_pass_to_tier2: bool = False,
    tau_tier2_novelty: Optional[float] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    from nonattention.memory.active_forgetting import ActiveForgettingBuffer
    from nonattention.memory.embedding_constraints import EmbeddingConstraintTable, RoutinePrototypeBank
    from nonattention.routers.stage0_gate import Stage0NotAttentionGate, flush_pending_tier2

    table = EmbeddingConstraintTable(embedder=embedder, threshold=tau_embed)
    bank = RoutinePrototypeBank(max_prototypes=max_prototypes)
    forgetting = ActiveForgettingBuffer()
    gate = Stage0NotAttentionGate(
        client=client,
        embedder=embedder,
        constraint_table=table,
        prototype_bank=bank,
        forgetting=forgetting,
        tau_novelty=tau_novelty,
        tau_embed=tau_embed,
        pulse_k=pulse_k,
        warmup_chunks=warmup_chunks,
        verify_collisions=verify_collisions,
        predict_violations=(violation_examples > 0),
        violation_examples_per_rule=violation_examples,
        verifier=verifier,
        defer_tier2=batch_tier2,
        route_novel_pass_to_tier2=route_novel_pass_to_tier2,
        tau_tier2_novelty=tau_tier2_novelty,
    )

    records: List[Dict[str, Any]] = []
    all_pending: List[Dict[str, Any]] = []
    total_tier1 = 0
    total_tier2 = 0
    total_skips = 0
    embed_latencies: List[float] = []

    t0 = time.perf_counter()
    # Phase 1: Stream all held-out test streams (zero Tier-2 swaps when batch_tier2=True).
    for idx, stream in enumerate(test_streams):
        gate.reset()
        results = []
        for chunk in stream.get("chunks", []):
            res = gate.process_chunk(chunk)
            results.append(res)
            embed_latencies.append(float(getattr(res, "embed_ms", 0.0) or 0.0))

        st = gate.stats()
        total_tier1 += int(st.get("tier1_calls", st.get("llm_calls", 0)))
        total_tier2 += int(st.get("tier2_calls", 0))
        total_skips += int(st.get("stage0_skips", 0))
        if batch_tier2:
            all_pending.extend(gate.drain_pending_tier2())
        records.append({
            "stream": stream,
            "results": results,
            "forgetting_stats": None if batch_tier2 else st,
        })
        if verbose and ((idx + 1) % 6 == 0 or idx + 1 == len(test_streams)):
            print(
                f"[exp06:cascade] phase1 {idx + 1}/{len(test_streams)} test streams "
                f"(skips={total_skips}, t1={total_tier1}, queued_t2={len(all_pending)})",
                file=sys.stderr,
                flush=True,
            )

    # Phase 2: Single contiguous Tier-2 batch across all queued collisions.
    if batch_tier2 and all_pending:
        if verbose:
            print(
                f"[exp06:cascade] phase2 flushing {len(all_pending)} queued Tier-2 collisions in one batch...",
                file=sys.stderr,
                flush=True,
            )
        flush_summary = flush_pending_tier2(all_pending, verifier)
        total_tier2 += int(flush_summary.get("tier2_calls", 0))
        if verbose:
            print(
                f"[exp06:cascade] phase2 complete: t2_calls={flush_summary['tier2_calls']}, "
                f"t2_escalations={flush_summary['tier2_escalations']}, "
                f"t2_ms={flush_summary['tier2_latency_ms']:.1f}",
                file=sys.stderr,
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 3)

    # Phase 3: Build final funnel diagnostics & audit logs after Tier-2 mutations.
    missed_violations: List[Dict[str, Any]] = []
    audit_alerts: List[Dict[str, Any]] = []
    subtle_total = 0
    subtle_stage0_caught = 0
    subtle_funnel_caught = 0

    for rec in records:
        stream = rec["stream"]
        chunk_by_idx = {c["idx"]: c for c in stream.get("chunks", [])}
        for res in rec["results"]:
            sigs = list(res.signals or [])
            stage0_hit = "stage0_collision" in sigs
            novelty_routed = "novelty_tier2_route" in sigs
            is_esc = str(res.decision).upper() == "ESCALATE"
            lbl = str(res.label).upper()
            chunk_text = (chunk_by_idx.get(res.chunk_idx) or {}).get("text", "")

            if lbl == "SUBTLE_VIOLATION":
                subtle_total += 1
                if stage0_hit:
                    subtle_stage0_caught += 1
                if stage0_hit or novelty_routed:
                    subtle_funnel_caught += 1
                if not is_esc:
                    missed_violations.append(
                        {
                            "stream_id": stream.get("stream_id"),
                            "domain": stream.get("domain"),
                            "rule_text": stream.get("quiet_rule_text"),
                            "violation_text": chunk_text,
                            "chunk_idx": res.chunk_idx,
                            "novelty": getattr(res, "novelty", None),
                            "d_hash": res.d_hash,
                            "tau_embed": tau_embed,
                            "stage0_caught": stage0_hit,
                            "novelty_routed": novelty_routed,
                            "signals": sigs,
                            "tier": getattr(res, "tier", "tier1"),
                            "tier2_reason": getattr(res, "audit_reason", None),
                        }
                    )

            if is_esc and (lbl in ("SUBTLE_VIOLATION", "RULE") or getattr(res, "tier", "tier1") == "tier2"):
                audit_alerts.append(
                    {
                        "stream_id": stream.get("stream_id"),
                        "domain": stream.get("domain"),
                        "chunk_idx": res.chunk_idx,
                        "label": lbl,
                        "tier": getattr(res, "tier", "tier1"),
                        "signals": sigs,
                        "matched_rule": res.matched_rule,
                        "event_text": chunk_text,
                        "d_hash": res.d_hash,
                        "audit_reason": getattr(res, "audit_reason", None),
                    }
                )

    m = aggregate_metrics(records)
    chunks = m["chunks_evaluated"]
    total_llm = total_tier1 + total_tier2
    per_dom = _per_domain_funnel(records)
    t2_screen_calls = int(getattr(verifier, "screen_calls", total_tier2))
    t2_explain_calls = int(getattr(verifier, "explain_calls", total_tier2))
    m.update(
        {
            "total_llm_calls": total_llm,
            "tier1_calls": total_tier1,
            "tier2_calls": total_tier2,
            "tier2_screen_calls": t2_screen_calls,
            "tier2_explain_calls": t2_explain_calls,
            "stage0_skips": total_skips,
            "llm_calls_skipped_pct": round(100.0 * total_skips / chunks, 2) if chunks else 0.0,
            "stage0_collision_recall_pct": round(100.0 * subtle_stage0_caught / subtle_total, 2) if subtle_total else 0.0,
            "stage0_funnel_recall_pct": round(100.0 * subtle_funnel_caught / subtle_total, 2) if subtle_total else 0.0,
            "unseen_paraphrase_recall_pct": m["subtle_violation_recall_paraphrased_pct"],
            "avg_embed_ms": round(sum(embed_latencies) / len(embed_latencies), 3) if embed_latencies else 0.0,
            "wall_clock_sec": elapsed,
            "elapsed_sec": elapsed,
            "batch_tier2": batch_tier2,
            "route_novel_to_tier2": route_novel_pass_to_tier2,
            "per_domain": per_dom,
            "missed_violations_count": len(missed_violations),
            "audit_alerts_count": len(audit_alerts),
        }
    )
    return {
        "metrics": m,
        "missed_violations": missed_violations,
        "audit_alerts": audit_alerts,
    }


def _fmt_pp(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "N/A"
    diff = b - a
    return "0.0 pp" if abs(diff) < 1e-9 else f"{diff:+.1f} pp"


def _fmt_pct_delta(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "N/A"
    if a == 0:
        return "0.0%" if b == 0 else f"{b - a:+.2f}"
    return f"{((b - a) / a) * 100.0:+.1f}%"


def format_exp06_markdown(
    stateless: Dict[str, Any],
    cascade: Dict[str, Any],
    power_stateless: Optional[Dict[str, Any]] = None,
    power_cascade: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    meta = meta or {}
    n_streams = cascade.get("streams_evaluated") or stateless.get("streams_evaluated") or 0
    n_chunks = cascade.get("chunks_evaluated") or stateless.get("chunks_evaluated") or 0
    t1_mod = meta.get("model", "gemma4:e2b")
    emb_mod = meta.get("embed_model", "all-minilm")
    t2_mod = meta.get("verifier_model", "gemma4:e4b")

    def _m(d: Dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k)
        return float(v) if v is not None else None

    def _f(v: Optional[float], unit: str = "%", dec: int = 1) -> str:
        return "N/A" if v is None else f"{v:.{dec}f}{unit}"

    pa = power_stateless or {}
    pb = power_cascade or {}
    has_power = bool(pa or pb)
    measured_a = bool(pa.get("power_measured")) and pa.get("sample_count", 0) > 0
    measured_b = bool(pb.get("power_measured")) and pb.get("sample_count", 0) > 0

    el_a = pa.get("elapsed_sec") if pa else stateless.get("wall_clock_sec")
    el_b = pb.get("elapsed_sec") if pb else cascade.get("wall_clock_sec")

    show_funnel = bool(meta.get("route_novel_to_tier2")) or (
        float(cascade.get("stage0_funnel_recall_pct", 0.0) or 0.0)
        > float(cascade.get("stage0_collision_recall_pct", 0.0) or 0.0)
    )
    rows = [
        (
            "**Total LLM Calls (Tier-1 + Tier-2)**",
            f"{int(stateless.get('total_llm_calls', 0))} (`{int(stateless.get('tier1_calls', 0))}` + `0`)",
            f"{int(cascade.get('total_llm_calls', 0))} (`{int(cascade.get('tier1_calls', 0))}` + `{int(cascade.get('tier2_calls', 0))}`)",
            _fmt_pct_delta(_m(stateless, "total_llm_calls"), _m(cascade, "total_llm_calls")),
        ),
        ("**Stage-0 Skips (% Chunks)**", _f(_m(stateless, "llm_calls_skipped_pct")), _f(_m(cascade, "llm_calls_skipped_pct")), _fmt_pp(_m(stateless, "llm_calls_skipped_pct"), _m(cascade, "llm_calls_skipped_pct"))),
        ("**Noise Drop Rate (%)**", _f(_m(stateless, "noise_drop_rate_pct")), _f(_m(cascade, "noise_drop_rate_pct")), _fmt_pp(_m(stateless, "noise_drop_rate_pct"), _m(cascade, "noise_drop_rate_pct"))),
        ("**Standard Anomaly Recall (%)**", _f(_m(stateless, "standard_anomaly_recall_pct")), _f(_m(cascade, "standard_anomaly_recall_pct")), _fmt_pp(_m(stateless, "standard_anomaly_recall_pct"), _m(cascade, "standard_anomaly_recall_pct"))),
        ("**Stage-0 Collision Recall (Funnel)**", "—", _f(_m(cascade, "stage0_collision_recall_pct")), "Stage-0 gate"),
    ]
    if show_funnel:
        rows.append((
            "**Stage-0 Funnel Recall (to Tier-2)**",
            "—",
            _f(_m(cascade, "stage0_funnel_recall_pct")),
            "Collision + Novelty",
        ))
    rows.extend([
        ("**Unseen Paraphrase Recall (End-to-End)**", _f(_m(stateless, "unseen_paraphrase_recall_pct")), _f(_m(cascade, "unseen_paraphrase_recall_pct")), _fmt_pp(_m(stateless, "unseen_paraphrase_recall_pct"), _m(cascade, "unseen_paraphrase_recall_pct"))),
        ("**Precision (%)**", _f(_m(stateless, "precision_pct")), _f(_m(cascade, "precision_pct")), _fmt_pp(_m(stateless, "precision_pct"), _m(cascade, "precision_pct"))),
        ("**Context Bytes Dropped (%)**", _f(_m(stateless, "context_bytes_dropped_pct")), _f(_m(cascade, "context_bytes_dropped_pct")), _fmt_pp(_m(stateless, "context_bytes_dropped_pct"), _m(cascade, "context_bytes_dropped_pct"))),
        ("**Avg Latency (ms/chunk)**", _f(_m(stateless, "avg_latency_ms_per_chunk"), " ms", 2), _f(_m(cascade, "avg_latency_ms_per_chunk"), " ms", 2), _fmt_pct_delta(_m(stateless, "avg_latency_ms_per_chunk"), _m(cascade, "avg_latency_ms_per_chunk"))),
        ("**Wall-Clock Elapsed (s)**", _f(el_a, " s", 1), _f(el_b, " s", 1), _fmt_pct_delta(el_a, el_b)),
    ])

    if has_power:
        avg_wa = pa.get("avg_power_watts") if measured_a else None
        avg_wb = pb.get("avg_power_watts") if measured_b else None
        ja = pa.get("total_energy_joules") if measured_a else None
        jb = pb.get("total_energy_joules") if measured_b else None
        rows.extend([
            ("**Avg SoC Power (Watts)**", _f(avg_wa, " W", 2), _f(avg_wb, " W", 2), _fmt_pct_delta(avg_wa, avg_wb)),
            ("**Total Energy (Joules)**", _f(ja, " J", 1), _f(jb, " J", 1), _fmt_pct_delta(ja, jb)),
        ])

    lines = [
        f"| Metric (Exp 06 Enterprise Audit: {n_streams} held-out streams / {n_chunks} events • `{emb_mod}` -> `{t1_mod}` -> `{t2_mod}`) | Stateless (`{t1_mod}`) | 3-Tier Cascade | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, a_s, b_s, d_s in rows:
        lines.append(f"| {name} | {a_s} | {b_s} | {d_s} |")

    # Per-domain breakdown
    dom_a = stateless.get("per_domain") or {}
    dom_b = cascade.get("per_domain") or {}
    all_doms = sorted(set(dom_a.keys()) | set(dom_b.keys()))
    if all_doms:
        funnel_col = "Stage-0 -> Tier-2 Funnel" if show_funnel else "Stage-0 Collision Recall"
        lines.extend([
            "",
            f"| Enterprise Vertical | Stateless Recall | {funnel_col} | 3-Tier End-to-End Recall |",
            "| :--- | ---: | ---: | ---: |",
        ])
        for dom in all_doms:
            da = dom_a.get(dom, {})
            db = dom_b.get(dom, {})
            sa = f"{da.get('e2e_caught', 0)}/{da.get('subtle_total', 0)} ({da.get('unseen_paraphrase_recall_pct', 0.0):.1f}%)"
            if show_funnel:
                fc = db.get("stage0_funnel_caught", db.get("stage0_caught", 0))
                fp = db.get("stage0_funnel_recall_pct", db.get("stage0_collision_recall_pct", 0.0))
                s0 = f"{fc}/{db.get('subtle_total', 0)} ({fp:.1f}%)"
            else:
                s0 = f"{db.get('stage0_caught', 0)}/{db.get('subtle_total', 0)} ({db.get('stage0_collision_recall_pct', 0.0):.1f}%)"
            sb = f"{db.get('e2e_caught', 0)}/{db.get('subtle_total', 0)} ({db.get('unseen_paraphrase_recall_pct', 0.0):.1f}%)"
            lines.append(f"| `{dom}` | {sa} | {s0} | {sb} |")

    notes: List[str] = []
    if meta.get("tau_novelty") is not None and meta.get("tau_embed") is not None:
        extras = ["zero lexicon", f"{meta.get('violation_examples', 5)} TRIZ #10 examples/rule"]
        if meta.get("tau_tier2_novelty") is not None:
            extras.append(f"`tau_tier2_novelty={meta['tau_tier2_novelty']:.4f}`")
        if meta.get("tier2_fast_screen"):
            extras.append(
                f"Tier-2 fast-screen (`screen={cascade.get('tier2_screen_calls', 0)}`, "
                f"`explain={cascade.get('tier2_explain_calls', 0)}`)"
            )
        notes.append(
            f"Recall-priority thresholds fitted strictly on calibration split: "
            f"`tau_novelty={meta['tau_novelty']:.4f}`, `tau_embed={meta['tau_embed']:.4f}` "
            f"({', '.join(extras)})."
        )
    if meta.get("mock"):
        notes.append("Ran in `--mock` offline mode; unset `--mock` / `MOCK=0` for live Ollama 3-tier M1 run.")
    if has_power and not (bool(pa.get("power_measured")) and bool(pb.get("power_measured"))):
        notes.append("Power telemetry skipped (`--no-power`); run `sudo PYTHON=$(which python3) ./run_exp06_benchmark.sh` for real M1 Watts & Joules.")
    if notes:
        lines.append("")
        for n in notes:
            lines.append(f"> {n}")
    return "\n".join(lines) + "\n"


def _load_optional(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text())


def _extract_arm(payload: Dict[str, Any], key: str) -> Dict[str, Any]:
    if key in payload and isinstance(payload[key], dict):
        return payload[key]
    if "metrics" in payload and isinstance(payload["metrics"], dict):
        return payload["metrics"]
    return payload


def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="data/enterprise_audit_trap.jsonl")
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--embed-model", default="all-minilm")
    ap.add_argument("--verifier-model", default="gemma4:e4b")
    ap.add_argument("--verifier-think", action="store_true", default=False)
    batch_group = ap.add_mutually_exclusive_group()
    batch_group.add_argument("--batch-tier2", dest="batch_tier2", action="store_true", default=True,
                             help="Queue Stage-0 collisions during Phase 1 and flush Tier-2 in one contiguous batch (default)")
    batch_group.add_argument("--no-batch-tier2", dest="batch_tier2", action="store_false",
                             help="Verify Stage-0 collisions inline with Tier-2")
    nov_group = ap.add_mutually_exclusive_group()
    nov_group.add_argument("--route-novel-to-tier2", dest="route_novel_to_tier2", action="store_true", default=False,
                           help="Route post-warmup novel Tier-1 PASS chunks to Tier-2 against top-1 rule")
    nov_group.add_argument("--no-route-novel-to-tier2", dest="route_novel_to_tier2", action="store_false")
    fs_group = ap.add_mutually_exclusive_group()
    fs_group.add_argument("--tier2-fast-screen", dest="tier2_fast_screen", action="store_true", default=False,
                          help="Use Tier-2 Token-0 log-odds fast screen + explain-on-escalate")
    fs_group.add_argument("--no-tier2-fast-screen", dest="tier2_fast_screen", action="store_false")
    ap.add_argument("--tier2-log-odds-threshold", type=float, default=0.0)
    ap.add_argument("--violation-examples", type=int, default=5)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--mode", choices=["gut-logodds", "binary"], default="gut-logodds")
    ap.add_argument("--log-odds-threshold", type=float, default=-2.0)
    ap.add_argument("--pulse-k", type=int, default=32)
    ap.add_argument("--warmup-chunks", type=int, default=5)
    ap.add_argument("--max-prototypes", type=int, default=16)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--calibration-json", default=None)
    ap.add_argument("--limit-test-streams", type=int, default=None)
    ap.add_argument("--only", choices=["stateless", "cascade", "both"], default="both")
    ap.add_argument("--merge-stateless", default=None)
    ap.add_argument("--merge-cascade", default=None)
    ap.add_argument("--power-stateless", default=None)
    ap.add_argument("--power-cascade", default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--warmup-only", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default="results/exp06/exp06_report.json")
    ap.add_argument("--table-out", default="results/exp06/pr_summary_table.md")
    ap.add_argument("--missed-out", default=None)
    ap.add_argument("--audit-out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    # Merge-only mode
    if args.merge_stateless or args.merge_cascade:
        if not (args.merge_stateless and args.merge_cascade):
            ap.error("Both --merge-stateless and --merge-cascade are required when merging")
        a_raw = json.loads(Path(args.merge_stateless).read_text())
        b_raw = json.loads(Path(args.merge_cascade).read_text())
        st_m = _extract_arm(a_raw, "stateless")
        ca_m = _extract_arm(b_raw, "cascade")
        pa = _load_optional(args.power_stateless)
        pb = _load_optional(args.power_cascade)
        cal = _load_optional(args.calibration_json)
        merged_cfg = dict(b_raw.get("config") or a_raw.get("config") or {})
        if cal:
            merged_cfg.setdefault("tau_novelty", cal.get("tau_novelty"))
            merged_cfg.setdefault("tau_embed", cal.get("tau_embed"))
            if "tau_tier2_novelty" in cal:
                merged_cfg.setdefault("tau_tier2_novelty", cal.get("tau_tier2_novelty"))
        if pa and pa.get("power_measured") and pa.get("sample_count", 0) > 0:
            st_m["avg_power_watts"] = pa["avg_power_watts"]
            st_m["total_energy_joules"] = pa["total_energy_joules"]
            st_m["wall_clock_sec"] = pa["elapsed_sec"]
        if pb and pb.get("power_measured") and pb.get("sample_count", 0) > 0:
            ca_m["avg_power_watts"] = pb["avg_power_watts"]
            ca_m["total_energy_joules"] = pb["total_energy_joules"]
            ca_m["wall_clock_sec"] = pb["elapsed_sec"]
        report = {
            "config": merged_cfg,
            "calibration": cal,
            "stateless": st_m,
            "cascade": ca_m,
            "power_stateless": pa,
            "power_cascade": pb,
        }
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        table = format_exp06_markdown(st_m, ca_m, pa, pb, meta=merged_cfg)
        if args.table_out:
            tp = Path(args.table_out)
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_text(table)
        sys.stdout.write(table)
        return 0

    from nonattention.clients.gemma_gate import ModelNotFoundError
    from nonattention.memory.embedding_constraints import EmbedModelNotFoundError
    from nonattention.routers.stage0_gate import calibrate_stage0_thresholds

    client = _build_client(args)
    embedder = _build_embedder(args)
    verifier = _build_verifier(args)

    try:
        if not args.mock:
            rc = _check_all_models(client, embedder, verifier, args)
            if rc != 0:
                return rc

        if args.warmup_only:
            if not args.mock:
                # Warm up embedder + Tier-1 LAST (after verifying verifier_model exists)
                # so gemma4:e2b + all-minilm are hot in Metal RAM when Arm A & Phase 1 start.
                ms_e = float(embedder.warmup())
                ms1 = float(client.warmup())
                print(
                    f"[exp06] warmup complete (verified {args.verifier_model} present): "
                    f"{args.embed_model}={ms_e:.1f}ms, {args.model}={ms1:.1f}ms",
                    file=sys.stderr,
                )
            return 0

        all_streams = load_streams(args.dataset)
        splits = split_streams(all_streams)
        cal_streams = splits["calibration"]
        test_streams = splits["test"]
        if args.limit_test_streams is not None:
            test_streams = test_streams[: args.limit_test_streams]

        if args.calibrate_only:
            if not cal_streams:
                print(f"ERROR: No `split == 'calibration'` streams in {args.dataset}", file=sys.stderr)
                return 2
            predict_viol = args.violation_examples > 0
            cal_res = calibrate_stage0_thresholds(
                cal_streams,
                embedder=embedder,
                warmup_chunks=args.warmup_chunks,
                max_prototypes=args.max_prototypes,
                client=client,
                predict_violations=predict_viol,
                violation_examples_per_rule=args.violation_examples,
                recall_priority=True,
            )
            cal_payload = {
                "dataset": args.dataset,
                "model": args.model,
                "embed_model": args.embed_model,
                "verifier_model": args.verifier_model,
                "predict_violations": predict_viol,
                "violation_examples_per_rule": args.violation_examples,
                "recall_priority": True,
                "mock": args.mock,
                "calibration_stream_ids": [s.get("stream_id") for s in cal_streams],
                **cal_res,
            }
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(cal_payload, indent=2) + "\n")
            print(json.dumps(cal_payload, indent=2))
            return 0

        if not test_streams:
            print(f"ERROR: No `split == 'test'` streams in {args.dataset}", file=sys.stderr)
            return 2

        if not args.mock and not args.no_warmup:
            embedder.warmup()
            client.warmup()

        cal_data = _load_optional(args.calibration_json)
        tau_novelty = cal_data.get("tau_novelty") if cal_data else None
        tau_embed = cal_data.get("tau_embed") if cal_data else None
        tau_tier2_novelty = cal_data.get("tau_tier2_novelty") if cal_data else None

        if args.only in ("cascade", "both") and (tau_novelty is None or tau_embed is None):
            if cal_streams:
                cal_data = calibrate_stage0_thresholds(
                    cal_streams,
                    embedder=embedder,
                    warmup_chunks=args.warmup_chunks,
                    max_prototypes=args.max_prototypes,
                    client=client,
                    predict_violations=(args.violation_examples > 0),
                    violation_examples_per_rule=args.violation_examples,
                    recall_priority=True,
                )
                tau_novelty = float(cal_data["tau_novelty"])
                tau_embed = float(cal_data["tau_embed"])
                tau_tier2_novelty = cal_data.get("tau_tier2_novelty", tau_novelty)
            else:
                tau_novelty, tau_embed = 0.22, 0.35
                tau_tier2_novelty = tau_novelty
        if tau_tier2_novelty is None:
            tau_tier2_novelty = tau_novelty

        run_cfg = {
            "dataset": args.dataset,
            "model": args.model,
            "embed_model": args.embed_model,
            "verifier_model": args.verifier_model,
            "verifier_think": args.verifier_think,
            "batch_tier2": args.batch_tier2,
            "route_novel_to_tier2": args.route_novel_to_tier2,
            "tier2_fast_screen": args.tier2_fast_screen,
            "tier2_log_odds_threshold": args.tier2_log_odds_threshold,
            "predict_violations": args.violation_examples > 0,
            "violation_examples": args.violation_examples,
            "host": args.host,
            "mode": args.mode,
            "log_odds_threshold": args.log_odds_threshold,
            "pulse_k": args.pulse_k,
            "warmup_chunks": args.warmup_chunks,
            "max_prototypes": args.max_prototypes,
            "tau_novelty": tau_novelty,
            "tau_embed": tau_embed,
            "tau_tier2_novelty": tau_tier2_novelty,
            "recall_priority": True,
            "test_streams_count": len(test_streams),
            "mock": args.mock,
        }

        out_p = Path(args.out)
        missed_p = Path(args.missed_out) if args.missed_out else out_p.parent / "missed_violations.jsonl"
        audit_p = Path(args.audit_out) if args.audit_out else out_p.parent / "audit_alerts.jsonl"

        if args.only == "stateless":
            st_m = evaluate_stateless_arm(test_streams, client, verbose=not args.quiet)
            payload = {"config": run_cfg, "arm": "stateless", "stateless": st_m, "metrics": st_m}
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n")
            print(json.dumps(st_m, indent=2))
            return 0

        if args.only == "cascade":
            ca_res = evaluate_cascade_arm(
                test_streams,
                client=client,
                embedder=embedder,
                verifier=verifier,
                tau_novelty=float(tau_novelty),
                tau_embed=float(tau_embed),
                pulse_k=args.pulse_k,
                warmup_chunks=args.warmup_chunks,
                max_prototypes=args.max_prototypes,
                violation_examples=args.violation_examples,
                batch_tier2=args.batch_tier2,
                route_novel_pass_to_tier2=args.route_novel_to_tier2,
                tau_tier2_novelty=float(tau_tier2_novelty) if tau_tier2_novelty is not None else None,
                verbose=not args.quiet,
            )
            ca_m = ca_res["metrics"]
            payload = {"config": run_cfg, "arm": "cascade", "cascade": ca_m, "metrics": ca_m}
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n")
            _write_jsonl(missed_p, ca_res["missed_violations"])
            _write_jsonl(audit_p, ca_res["audit_alerts"])
            print(json.dumps(ca_m, indent=2))
            return 0

        st_m = evaluate_stateless_arm(test_streams, client, verbose=not args.quiet)
        ca_res = evaluate_cascade_arm(
            test_streams,
            client=client,
            embedder=embedder,
            verifier=verifier,
            tau_novelty=float(tau_novelty),
            tau_embed=float(tau_embed),
            pulse_k=args.pulse_k,
            warmup_chunks=args.warmup_chunks,
            max_prototypes=args.max_prototypes,
            violation_examples=args.violation_examples,
            batch_tier2=args.batch_tier2,
            route_novel_pass_to_tier2=args.route_novel_to_tier2,
            tau_tier2_novelty=float(tau_tier2_novelty) if tau_tier2_novelty is not None else None,
            verbose=not args.quiet,
        )
        ca_m = ca_res["metrics"]
    except (ModelNotFoundError, EmbedModelNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    finally:
        for obj in (client, embedder, verifier):
            if hasattr(obj, "close"):
                obj.close()

    report = {
        "config": run_cfg,
        "calibration": cal_data,
        "stateless": st_m,
        "cascade": ca_m,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _write_jsonl(missed_p, ca_res["missed_violations"])
    _write_jsonl(audit_p, ca_res["audit_alerts"])

    table = format_exp06_markdown(st_m, ca_m, meta=run_cfg)
    if args.table_out:
        tp = Path(args.table_out)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(table)
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
