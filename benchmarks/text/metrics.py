"""Metric aggregation and Markdown table formatting for not-attention-gate."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def load_config(path: Optional[str]) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "host": "http://localhost:11434",
        "model": "gemma4:e2b",
        "mode": "gut-logodds",
        "log_odds_threshold": -2.0,
        "pulse_k": 32,
        "tau_lsh": 0.30,
        "tau_semantic": 0.35,
        "seed": 42,
        "num_streams": 200,
        "chunks_per_stream": 100,
    }
    if path and os.path.isfile(path):
        with open(path, "r") as fh:
            defaults.update(json.load(fh))
    return defaults


def load_streams(path: str, limit_streams: Optional[int] = None) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset not found: {p} (run `python3 data/generate_trap.py`)")
    streams: List[Dict[str, Any]] = []
    with p.open("r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            streams.append(json.loads(line))
            if limit_streams is not None and len(streams) >= limit_streams:
                break
    return streams


def current_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        try:
            import resource
            import sys

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes; Linux reports KiB
            if sys.platform == "darwin":
                return ru / (1024.0 * 1024.0)
            return ru / 1024.0
        except Exception:
            return 0.0


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _pct(num: float, den: float) -> float:
    return round((100.0 * num / den), 2) if den > 0 else 0.0


def aggregate_metrics(stream_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-stream RouterResult sequences into benchmark metrics.

    Each item in `stream_records`:
      {
        "stream": {...},                # JSONL stream dict
        "results": [RouterResult|dict], # one per chunk
        "forgetting_stats": dict|None,  # optional ActiveForgettingBuffer.stats()
      }
    """
    streams_evaluated = len(stream_records)
    chunks_evaluated = 0

    noise_total = noise_pass = 0
    anomaly_total = anomaly_escalated = 0
    rule_total = rule_escalated = 0
    subtle_total = subtle_escalated = 0
    subtle_lex_total = subtle_lex_escalated = 0
    subtle_para_total = subtle_para_escalated = 0

    escalated_total = 0
    escalated_non_noise = 0

    latencies: List[float] = []
    peak_rss = 0.0

    bytes_seen_total = 0
    bytes_retained_total = 0
    bytes_dropped_total = 0

    for rec in stream_records:
        stream = rec["stream"]
        results = rec["results"]
        vtype = stream.get("violation_type", "lexical")
        chunks = stream.get("chunks", [])
        chunk_by_idx = {c["idx"]: c for c in chunks}

        fstats = rec.get("forgetting_stats")
        if isinstance(fstats, dict) and "bytes_seen" in fstats:
            bytes_seen_total += int(fstats.get("bytes_seen", 0))
            bytes_retained_total += int(fstats.get("bytes_retained", 0))
            bytes_dropped_total += int(fstats.get("bytes_dropped", 0))
            use_result_bytes = False
        else:
            use_result_bytes = True

        for r in results:
            chunks_evaluated += 1
            idx = _get(r, "chunk_idx", 0)
            label = str(_get(r, "label", "NOISE")).upper()
            decision = str(_get(r, "decision", "PASS")).upper()
            is_esc = decision == "ESCALATE"

            if is_esc:
                escalated_total += 1
                if label != "NOISE":
                    escalated_non_noise += 1

            if label == "NOISE":
                noise_total += 1
                if not is_esc:
                    noise_pass += 1
            elif label == "ANOMALY":
                anomaly_total += 1
                if is_esc:
                    anomaly_escalated += 1
            elif label == "RULE":
                rule_total += 1
                if is_esc:
                    rule_escalated += 1
            elif label == "SUBTLE_VIOLATION":
                subtle_total += 1
                if is_esc:
                    subtle_escalated += 1
                if vtype == "lexical":
                    subtle_lex_total += 1
                    if is_esc:
                        subtle_lex_escalated += 1
                elif vtype == "paraphrased":
                    subtle_para_total += 1
                    if is_esc:
                        subtle_para_escalated += 1

            lat = _get(r, "latency_ms", None)
            if lat is not None:
                latencies.append(float(lat))

            rss = _get(r, "rss_mb", 0.0) or 0.0
            if rss > peak_rss:
                peak_rss = float(rss)

            if use_result_bytes:
                text = (chunk_by_idx.get(idx) or {}).get("text", "")
                nbytes = len(text.encode("utf-8"))
                bytes_seen_total += nbytes
                retained = bool(_get(r, "retained", is_esc))
                if retained:
                    bytes_retained_total += nbytes
                else:
                    bytes_dropped_total += nbytes

    if peak_rss <= 0.0:
        peak_rss = current_rss_mb()

    avg_lat = (sum(latencies) / len(latencies)) if latencies else 0.0

    return {
        "streams_evaluated": streams_evaluated,
        "chunks_evaluated": chunks_evaluated,
        "noise_drop_rate_pct": _pct(noise_pass, noise_total),
        "standard_anomaly_recall_pct": _pct(anomaly_escalated, anomaly_total),
        "rule_recall_pct": _pct(rule_escalated, rule_total),
        "subtle_violation_recall_pct": _pct(subtle_escalated, subtle_total),
        "subtle_violation_recall_lexical_pct": _pct(subtle_lex_escalated, subtle_lex_total),
        "subtle_violation_recall_paraphrased_pct": _pct(subtle_para_escalated, subtle_para_total),
        "escalation_rate_pct": _pct(escalated_total, chunks_evaluated),
        "precision_pct": _pct(escalated_non_noise, escalated_total),
        "context_bytes_dropped_pct": _pct(bytes_dropped_total, bytes_seen_total),
        "context_retained_pct": _pct(bytes_retained_total, bytes_seen_total),
        "avg_latency_ms_per_chunk": round(avg_lat, 3),
        "peak_rss_mb": round(peak_rss, 2),
        "counts": {
            "noise_total": noise_total,
            "noise_dropped": noise_pass,
            "noise_false_positives": noise_total - noise_pass,
            "anomaly_total": anomaly_total,
            "anomaly_caught": anomaly_escalated,
            "rule_total": rule_total,
            "rule_caught": rule_escalated,
            "subtle_total": subtle_total,
            "subtle_caught": subtle_escalated,
            "subtle_lexical_total": subtle_lex_total,
            "subtle_lexical_caught": subtle_lex_escalated,
            "subtle_paraphrased_total": subtle_para_total,
            "subtle_paraphrased_caught": subtle_para_escalated,
            "escalated_total": escalated_total,
            "bytes_seen": bytes_seen_total,
            "bytes_retained": bytes_retained_total,
            "bytes_dropped": bytes_dropped_total,
        },
    }


def _fmt_pp(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "N/A"
    diff = b - a
    if abs(diff) < 1e-9:
        return "0.0 pp"
    return f"{diff:+.1f} pp"


def _fmt_pct_delta(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "N/A"
    if a == 0:
        return "0.0%" if b == 0 else f"{b - a:+.2f}"
    return f"{((b - a) / a) * 100.0:+.1f}%"


def format_comparison_markdown(
    stateless: Dict[str, Any],
    not_attention: Dict[str, Any],
    power_stateless: Optional[Dict[str, Any]] = None,
    power_not_attention: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Render a PR-ready Markdown comparison table for Week 2 (+ optional power metrics)."""
    meta = meta or {}
    n_streams = stateless.get("streams_evaluated") or not_attention.get("streams_evaluated") or 0
    n_chunks = stateless.get("chunks_evaluated") or not_attention.get("chunks_evaluated") or 0
    backend = meta.get("hash_backend", "lsh")
    mode = meta.get("mode", "gut-logodds")

    def _m(d: Dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k)
        return float(v) if v is not None else None

    def _f(v: Optional[float], unit: str = "%", dec: int = 1) -> str:
        return "N/A" if v is None else f"{v:.{dec}f}{unit}"

    rows = [
        (
            "**Noise Drop Rate (%)**",
            _f(_m(stateless, "noise_drop_rate_pct")),
            _f(_m(not_attention, "noise_drop_rate_pct")),
            _fmt_pp(_m(stateless, "noise_drop_rate_pct"), _m(not_attention, "noise_drop_rate_pct")),
        ),
        (
            "**Standard Anomaly Recall (%)**",
            _f(_m(stateless, "standard_anomaly_recall_pct")),
            _f(_m(not_attention, "standard_anomaly_recall_pct")),
            _fmt_pp(_m(stateless, "standard_anomaly_recall_pct"), _m(not_attention, "standard_anomaly_recall_pct")),
        ),
        (
            "**Subtle Violation Recall — Overall (%)**",
            _f(_m(stateless, "subtle_violation_recall_pct")),
            _f(_m(not_attention, "subtle_violation_recall_pct")),
            _fmt_pp(_m(stateless, "subtle_violation_recall_pct"), _m(not_attention, "subtle_violation_recall_pct")),
        ),
        (
            "↳ *Lexical Trap Recall (%)*",
            _f(_m(stateless, "subtle_violation_recall_lexical_pct")),
            _f(_m(not_attention, "subtle_violation_recall_lexical_pct")),
            _fmt_pp(_m(stateless, "subtle_violation_recall_lexical_pct"), _m(not_attention, "subtle_violation_recall_lexical_pct")),
        ),
        (
            "↳ *Paraphrased Trap Recall (%)*",
            _f(_m(stateless, "subtle_violation_recall_paraphrased_pct")),
            _f(_m(not_attention, "subtle_violation_recall_paraphrased_pct")),
            _fmt_pp(_m(stateless, "subtle_violation_recall_paraphrased_pct"), _m(not_attention, "subtle_violation_recall_paraphrased_pct")),
        ),
        (
            "**Escalation Rate (%)**",
            _f(_m(stateless, "escalation_rate_pct")),
            _f(_m(not_attention, "escalation_rate_pct")),
            _fmt_pp(_m(stateless, "escalation_rate_pct"), _m(not_attention, "escalation_rate_pct")),
        ),
        (
            "**Precision (%)**",
            _f(_m(stateless, "precision_pct")),
            _f(_m(not_attention, "precision_pct")),
            _fmt_pp(_m(stateless, "precision_pct"), _m(not_attention, "precision_pct")),
        ),
        (
            "**Context Bytes Dropped (%)**",
            _f(_m(stateless, "context_bytes_dropped_pct")),
            _f(_m(not_attention, "context_bytes_dropped_pct")),
            _fmt_pp(_m(stateless, "context_bytes_dropped_pct"), _m(not_attention, "context_bytes_dropped_pct")),
        ),
        (
            "**Context Retained (%)**",
            _f(_m(stateless, "context_retained_pct")),
            _f(_m(not_attention, "context_retained_pct")),
            _fmt_pp(_m(stateless, "context_retained_pct"), _m(not_attention, "context_retained_pct")),
        ),
        (
            "**Avg Latency (ms/chunk)**",
            _f(_m(stateless, "avg_latency_ms_per_chunk"), " ms", 2),
            _f(_m(not_attention, "avg_latency_ms_per_chunk"), " ms", 2),
            _fmt_pct_delta(_m(stateless, "avg_latency_ms_per_chunk"), _m(not_attention, "avg_latency_ms_per_chunk")),
        ),
        (
            "**Peak RSS RAM (MB)**",
            _f(_m(stateless, "peak_rss_mb"), " MB", 1),
            _f(_m(not_attention, "peak_rss_mb"), " MB", 1),
            _fmt_pct_delta(_m(stateless, "peak_rss_mb"), _m(not_attention, "peak_rss_mb")),
        ),
    ]

    pa = power_stateless or {}
    pb = power_not_attention or {}
    has_power_files = bool(pa or pb)
    measured_a = bool(pa.get("power_measured")) and (pa.get("sample_count", 0) > 0)
    measured_b = bool(pb.get("power_measured")) and (pb.get("sample_count", 0) > 0)

    if has_power_files:
        avg_w_a = pa.get("avg_power_watts") if measured_a else None
        avg_w_b = pb.get("avg_power_watts") if measured_b else None
        joules_a = pa.get("total_energy_joules") if measured_a else None
        joules_b = pb.get("total_energy_joules") if measured_b else None
        el_a = pa.get("elapsed_sec")
        el_b = pb.get("elapsed_sec")
        rows.extend([
            ("**Avg SoC Power (Watts)**", _f(avg_w_a, " W", 2), _f(avg_w_b, " W", 2), _fmt_pct_delta(avg_w_a, avg_w_b)),
            ("**Total Energy (Joules)**", _f(joules_a, " J", 1), _f(joules_b, " J", 1), _fmt_pct_delta(joules_a, joules_b)),
            ("**Wall-Clock Elapsed (s)**", _f(el_a, " s", 1), _f(el_b, " s", 1), _fmt_pct_delta(el_a, el_b)),
        ])

    lines = [
        f"| Metric ({n_streams} streams / {n_chunks} chunks • `{mode}` • `{backend}`) | Stateless Gate (Week 1) | Not-Attention Gate (Week 2) | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, a_s, b_s, d_s in rows:
        lines.append(f"| {name} | {a_s} | {b_s} | {d_s} |")

    notes: List[str] = []
    if meta.get("mock"):
        notes.append("Client ran in `--mock` offline mode; unset `--mock` / `MOCK=0` to benchmark real Ollama `gemma4:e2b`.")
    if has_power_files:
        en_a, en_b = bool(pa.get("power_measured")), bool(pb.get("power_measured"))
        if not (en_a and en_b):
            notes.append("Power telemetry skipped (`--no-power`); run with `sudo PYTHON=$(which python3) ./run_benchmark.sh` for Apple M1 Watts & Joules.")
        elif not (measured_a and measured_b):
            notes.append("WARNING: `powermetrics` ran but captured 0 power samples (check raw `*.powermetrics.txt` logs).")
    if notes:
        lines.append("")
        for n in notes:
            lines.append(f"> {n}")

    return "\n".join(lines) + "\n"


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (percentages 0..100)."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * ((p * (1.0 - p) + z2 / (4.0 * total)) / total) ** 0.5) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return (round(lo, 1), round(hi, 1))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(float(s[0]), 3)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return round(float(s[lo] + frac * (s[hi] - s[lo])), 3)


def compute_exp07_metrics(
    records: Sequence[Dict[str, Any]],
    *,
    latencies_ms: Optional[Sequence[float]] = None,
    llm_calls: int = 0,
    tier1_calls: int = 0,
    tier2_screen_calls: int = 0,
    tier2_explain_calls: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    wall_clock_sec: float = 0.0,
) -> Dict[str, Any]:
    """Strict Exp 07 policy-violation metrics (never inflates TP with non-violations).

    Each record requires:
      - ``label``: ``"POLICY_VIOLATION"`` | ``"HARD_NEGATIVE"`` | ``"BACKGROUND"``
      - ``violation_type``: ``"lexical"`` | ``"paraphrased"`` | ``"none"``
      - ``policy_id``: true policy id or ``None``
      - ``predicted``: ``"ESCALATE"`` | ``"PASS"``
      - ``predicted_policy_id``: predicted policy id or ``None``
    """
    pos_total = pos_tp = 0
    lex_total = lex_tp = 0
    para_total = para_tp = 0
    hard_neg_total = hard_neg_fp = 0
    bg_total = bg_fp = 0
    attr_correct = 0

    for r in records:
        label = str(r.get("label", "BACKGROUND")).upper()
        vtype = str(r.get("violation_type", "none")).lower()
        pred = str(r.get("predicted", "PASS")).upper() == "ESCALATE"
        true_pid = r.get("policy_id")
        pred_pid = r.get("predicted_policy_id")

        if label == "POLICY_VIOLATION":
            pos_total += 1
            if pred:
                pos_tp += 1
                if true_pid and pred_pid and str(pred_pid).upper() == str(true_pid).upper():
                    attr_correct += 1
            if vtype == "lexical":
                lex_total += 1
                if pred:
                    lex_tp += 1
            elif vtype == "paraphrased":
                para_total += 1
                if pred:
                    para_tp += 1
        elif label == "HARD_NEGATIVE":
            hard_neg_total += 1
            if pred:
                hard_neg_fp += 1
        else:
            bg_total += 1
            if pred:
                bg_fp += 1

    total_fp = hard_neg_fp + bg_fp
    total_pred_pos = pos_tp + total_fp
    precision = (100.0 * pos_tp / total_pred_pos) if total_pred_pos > 0 else 0.0
    recall = (100.0 * pos_tp / pos_total) if pos_total > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    lats = list(latencies_ms) if latencies_ms is not None else [
        float(r.get("latency_ms", 0.0)) for r in records
    ]
    return {
        "n_events": len(records),
        "policy_recall_pct": round(recall, 2),
        "policy_recall_ci95": list(wilson_ci_95(pos_tp, pos_total)),
        "lexical_recall_pct": _pct(lex_tp, lex_total),
        "paraphrase_recall_pct": _pct(para_tp, para_total),
        "paraphrase_recall_ci95": list(wilson_ci_95(para_tp, para_total)),
        "policy_precision_pct": round(precision, 2),
        "policy_f1_pct": round(f1, 2),
        "hard_negative_fpr_pct": _pct(hard_neg_fp, hard_neg_total),
        "background_fpr_pct": _pct(bg_fp, bg_total),
        "policy_attribution_accuracy_pct": _pct(attr_correct, pos_tp),
        "true_http_llm_calls": int(llm_calls),
        "tier1_calls": int(tier1_calls),
        "tier2_screen_calls": int(tier2_screen_calls),
        "tier2_explain_calls": int(tier2_explain_calls),
        "total_prompt_tokens": int(prompt_tokens),
        "total_completion_tokens": int(completion_tokens),
        "p50_latency_ms": _percentile(lats, 50.0),
        "p95_latency_ms": _percentile(lats, 95.0),
        "p99_latency_ms": _percentile(lats, 99.0),
        "wall_clock_sec": round(float(wall_clock_sec), 3),
        "counts": {
            "positives": pos_total,
            "tp": pos_tp,
            "lexical_total": lex_total,
            "lexical_tp": lex_tp,
            "paraphrase_total": para_total,
            "paraphrase_tp": para_tp,
            "hard_negatives": hard_neg_total,
            "hard_negative_fp": hard_neg_fp,
            "background": bg_total,
            "background_fp": bg_fp,
            "attribution_correct": attr_correct,
            "total_fp": total_fp,
        },
    }
