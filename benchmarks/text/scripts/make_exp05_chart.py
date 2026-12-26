#!/usr/bin/env python3
"""Generate crisp publication-grade SVG chart for Experiment 05 (pure Python stdlib).

Shows Stateless Gate vs. Stage-0 Not-Attention (zero domain lexicon, held-out unseen
domains) across LLM Calls Skipped %, Unseen Paraphrase Recall %, Noise Drop %,
Context Forgotten %, and Total Energy (J) when measured.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _svg_open(w: int, h: int, title: str) -> List[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">',
        f"  <title>{escape(title)}</title>",
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="10"/>',
        f'  <style>text {{ font-family: {FONT}; }}</style>',
    ]


def build_exp05_overview_svg(
    report: Dict[str, Any],
    power_a: Optional[Dict[str, Any]] = None,
    power_b: Optional[Dict[str, Any]] = None,
) -> str:
    st = report.get("stateless", {})
    s0 = report.get("stage0", {})
    cfg = report.get("config", {})
    pa = power_a or report.get("power_stateless") or {}
    pb = power_b or report.get("power_stage0") or {}

    embed_model = cfg.get("embed_model", "all-minilm")
    mode = cfg.get("mode", "gut-logodds")
    n_streams = s0.get("streams_evaluated") or st.get("streams_evaluated") or 0
    n_chunks = s0.get("chunks_evaluated") or st.get("chunks_evaluated") or 0

    left_metrics: List[Tuple[str, float, float]] = [
        ("LLM Calls Skipped", float(st.get("llm_calls_skipped_pct", 0.0)), float(s0.get("llm_calls_skipped_pct", 0.0))),
        ("Unseen Paraphrase Recall", float(st.get("unseen_paraphrase_recall_pct", 0.0)), float(s0.get("unseen_paraphrase_recall_pct", 0.0))),
        ("Noise Drop Rate", float(st.get("noise_drop_rate_pct", 0.0)), float(s0.get("noise_drop_rate_pct", 0.0))),
        ("Standard Anomaly Recall", float(st.get("standard_anomaly_recall_pct", 0.0)), float(s0.get("standard_anomaly_recall_pct", 0.0))),
        ("Precision", float(st.get("precision_pct", 0.0)), float(s0.get("precision_pct", 0.0))),
        ("Context Forgotten", float(st.get("context_bytes_dropped_pct", 0.0)), float(s0.get("context_bytes_dropped_pct", 0.0))),
    ]

    right_metrics: List[Tuple[str, float, float, str]] = [
        ("LLM Calls", float(st.get("llm_calls", 0)), float(s0.get("llm_calls", 0)), ""),
        ("Avg Latency (ms)", float(st.get("avg_latency_ms_per_chunk", 0.0)), float(s0.get("avg_latency_ms_per_chunk", 0.0)), " ms"),
        ("Peak RSS (MB)", float(st.get("peak_rss_mb", 0.0)), float(s0.get("peak_rss_mb", 0.0)), " MB"),
    ]

    measured = (
        bool(pa.get("power_measured"))
        and bool(pb.get("power_measured"))
        and pa.get("sample_count", 0) > 0
        and pb.get("sample_count", 0) > 0
    )
    if measured:
        right_metrics.append(("Avg Power (W)", float(pa.get("avg_power_watts", 0.0)), float(pb.get("avg_power_watts", 0.0)), " W"))
        right_metrics.append(("Total Energy (J)", float(pa.get("total_energy_joules", 0.0)), float(pb.get("total_energy_joules", 0.0)), " J"))
        right_metrics.append(("Elapsed Time (s)", float(pa.get("elapsed_sec", 0.0)), float(pb.get("elapsed_sec", 0.0)), " s"))

    W = 1040
    row_h = 56
    n_rows = max(len(left_metrics), len(right_metrics))
    pt = 132
    H = pt + n_rows * row_h + 52

    title = "Experiment 05: Un-Leaked Stage-0 Not-Attention (Zero Lexicon • Held-Out Unseen Domains)"
    subtitle = f"{n_streams} held-out test streams ({n_chunks:,} chunks) • mode={mode} • embed={embed_model}"
    if cfg.get("predict_violations"):
        n_ex = cfg.get("violation_examples_per_rule", 3)
        subtitle += f" • +TRIZ#10 pred-viol ({n_ex}/rule)"
    if cfg.get("mock"):
        subtitle += " • offline mock client"

    out = _svg_open(W, H, title)
    out.append(f'  <text x="32" y="34" font-size="18" font-weight="700" fill="#0f172a">{escape(title)}</text>')
    out.append(f'  <text x="32" y="56" font-size="13" fill="#334155">{escape(subtitle)}</text>')

    # Dedicated legend band above plot area
    out.append(f'  <rect x="32" y="68" width="{W - 64}" height="32" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append('  <rect x="48" y="77" width="14" height="14" rx="3" fill="#dc2626"/>')
    out.append('  <text x="70" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Stateless Gate (Calls LLM on 100% of Chunks)</text>')
    out.append('  <rect x="385" y="77" width="14" height="14" rx="3" fill="#0284c7"/>')
    out.append(f'  <text x="407" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Stage-0 Not-Attention ({escape(embed_model)} + Prototype Skip + Collision Hash)</text>')

    # Left panel: percentage metrics (0-100%)
    p1_label_x = 205
    p1_bar_x = 216
    p1_bar_w = 240
    out.append('  <rect x="32" y="108" width="494" height="24" rx="5" fill="#f1f5f9"/>')
    out.append('  <text x="279" y="124" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">Skip Rate, Unseen Recall &amp; Forgetting (0–100%)</text>')

    for i, (name, va, vb) in enumerate(left_metrics):
        y0 = pt + 10 + i * row_h
        out.append(f'  <text x="{p1_label_x}" y="{y0 + 24}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">{escape(name)}</text>')
        wa = max((min(va, 100.0) / 100.0) * p1_bar_w, 4.0)
        wb = max((min(vb, 100.0) / 100.0) * p1_bar_w, 4.0)
        out.append(f'  <rect x="{p1_bar_x}" y="{y0 + 2}" width="{p1_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p1_bar_x}" y="{y0 + 2}" width="{wa:.1f}" height="18" rx="4" fill="#dc2626"/>')
        out.append(f'  <text x="{p1_bar_x + p1_bar_w + 8}" y="{y0 + 15}" font-size="12" font-weight="600" fill="#991b1b">{va:.1f}%</text>')

        out.append(f'  <rect x="{p1_bar_x}" y="{y0 + 24}" width="{p1_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p1_bar_x}" y="{y0 + 24}" width="{wb:.1f}" height="18" rx="4" fill="#0284c7"/>')
        out.append(f'  <text x="{p1_bar_x + p1_bar_w + 8}" y="{y0 + 37}" font-size="12" font-weight="700" fill="#0369a1">{vb:.1f}%</text>')

    # Right panel: LLM calls, latency, RAM & Apple M1 Energy
    p2_x = 550
    p2_label_x = p2_x + 148
    p2_bar_x = p2_label_x + 12
    p2_bar_w = 205
    out.append(f'  <rect x="{p2_x}" y="108" width="{W - p2_x - 32}" height="24" rx="5" fill="#f1f5f9"/>')
    out.append(f'  <text x="{p2_x + (W - p2_x - 32) / 2:.1f}" y="124" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">Compute, Latency &amp; M1 Energy Footprint</text>')

    for i, (name, va, vb, unit) in enumerate(right_metrics):
        y0 = pt + 10 + i * row_h
        vmax = max(va, vb, 1e-6)
        wa = max((va / vmax) * p2_bar_w, 4.0)
        wb = max((vb / vmax) * p2_bar_w, 4.0)
        fmt_a = f"{int(round(va))}" if unit == "" else (f"{va:.1f}{unit}" if unit in (" MB", " J", " s") else f"{va:.2f}{unit}")
        fmt_b = f"{int(round(vb))}" if unit == "" else (f"{vb:.1f}{unit}" if unit in (" MB", " J", " s") else f"{vb:.2f}{unit}")

        out.append(f'  <text x="{p2_label_x}" y="{y0 + 24}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">{escape(name)}</text>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 2}" width="{p2_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 2}" width="{wa:.1f}" height="18" rx="4" fill="#dc2626"/>')
        out.append(f'  <text x="{p2_bar_x + p2_bar_w + 8}" y="{y0 + 15}" font-size="12" font-weight="600" fill="#991b1b">{escape(fmt_a)}</text>')

        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 24}" width="{p2_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 24}" width="{wb:.1f}" height="18" rx="4" fill="#0284c7"/>')
        out.append(f'  <text x="{p2_bar_x + p2_bar_w + 8}" y="{y0 + 37}" font-size="12" font-weight="700" fill="#0369a1">{escape(fmt_b)}</text>')

    out.append(f'  <text x="32" y="{H - 18}" font-size="12" fill="#475569">Thresholds calibrated strictly on held-out calibration split • Zero domain synonym lexicon</text>')
    out.append("</svg>\n")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", default="results/exp05/exp05_report.json")
    ap.add_argument("--power-a", default=None)
    ap.add_argument("--power-b", default=None)
    ap.add_argument("--out", default="results/exp05/charts/exp05_overview.svg")
    args = ap.parse_args(argv)

    rep_p = Path(args.report)
    if not rep_p.is_file():
        print(f"ERROR: report not found: {rep_p}", file=sys.stderr)
        return 2
    report = json.loads(rep_p.read_text())
    pa = json.loads(Path(args.power_a).read_text()) if args.power_a and Path(args.power_a).is_file() else None
    pb = json.loads(Path(args.power_b).read_text()) if args.power_b and Path(args.power_b).is_file() else None

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(build_exp05_overview_svg(report, power_a=pa, power_b=pb))
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
