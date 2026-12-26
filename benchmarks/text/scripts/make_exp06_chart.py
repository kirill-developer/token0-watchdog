#!/usr/bin/env python3
"""Generate crisp publication-grade SVG chart for Experiment 06 (pure Python stdlib).

Shows Stateless Gate vs. 3-Tier Enterprise Audit Cascade (`all-minilm` -> `gemma4:e2b` -> `gemma4:e4b`)
across Calls Skipped %, Stage-0 vs. End-to-End Paraphrase Recall %, Precision %, Per-Domain Recall,
and Total Energy (J) when measured.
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


def build_exp06_cascade_svg(report: Dict[str, Any]) -> str:
    st = report.get("stateless", {})
    ca = report.get("cascade", {})
    cfg = report.get("config", {})
    pa = report.get("power_stateless") or {}
    pb = report.get("power_cascade") or {}

    t1 = cfg.get("model", "gemma4:e2b")
    emb = cfg.get("embed_model", "all-minilm")
    t2 = cfg.get("verifier_model", "gemma4:e4b")
    n_streams = ca.get("streams_evaluated") or st.get("streams_evaluated") or 0
    n_chunks = ca.get("chunks_evaluated") or st.get("chunks_evaluated") or 0

    use_funnel = bool(cfg.get("route_novel_to_tier2"))
    funnel_label = "Stage-0 Funnel Recall" if use_funnel else "Stage-0 Collision Recall"
    funnel_val = float(
        ca.get("stage0_funnel_recall_pct", ca.get("stage0_collision_recall_pct", 0.0))
        if use_funnel
        else ca.get("stage0_collision_recall_pct", 0.0)
    )
    left_metrics: List[Tuple[str, float, float]] = [
        ("LLM Calls Skipped", float(st.get("llm_calls_skipped_pct", 0.0)), float(ca.get("llm_calls_skipped_pct", 0.0))),
        (funnel_label, 0.0, funnel_val),
        ("End-to-End Paraphrase Recall", float(st.get("unseen_paraphrase_recall_pct", 0.0)), float(ca.get("unseen_paraphrase_recall_pct", 0.0))),
        ("Noise Drop Rate", float(st.get("noise_drop_rate_pct", 0.0)), float(ca.get("noise_drop_rate_pct", 0.0))),
        ("Precision", float(st.get("precision_pct", 0.0)), float(ca.get("precision_pct", 0.0))),
        ("Context Forgotten", float(st.get("context_bytes_dropped_pct", 0.0)), float(ca.get("context_bytes_dropped_pct", 0.0))),
    ]

    right_rows: List[Tuple[str, float, float, str]] = []
    dom_a = st.get("per_domain") or {}
    dom_b = ca.get("per_domain") or {}
    for dom in sorted(set(dom_a.keys()) | set(dom_b.keys())):
        right_rows.append((
            f"Recall: {dom}",
            float(dom_a.get(dom, {}).get("unseen_paraphrase_recall_pct", 0.0)),
            float(dom_b.get(dom, {}).get("unseen_paraphrase_recall_pct", 0.0)),
            "%",
        ))

    right_rows.append(("Total LLM Calls", float(st.get("total_llm_calls", 0)), float(ca.get("total_llm_calls", 0)), ""))
    measured = (
        bool(pa.get("power_measured"))
        and bool(pb.get("power_measured"))
        and pa.get("sample_count", 0) > 0
        and pb.get("sample_count", 0) > 0
    )
    if measured:
        right_rows.append(("Total Energy (J)", float(pa.get("total_energy_joules", 0.0)), float(pb.get("total_energy_joules", 0.0)), " J"))
        right_rows.append(("Elapsed Time (s)", float(pa.get("elapsed_sec", 0.0)), float(pb.get("elapsed_sec", 0.0)), " s"))
    else:
        right_rows.append(("Avg Latency (ms)", float(st.get("avg_latency_ms_per_chunk", 0.0)), float(ca.get("avg_latency_ms_per_chunk", 0.0)), " ms"))

    W = 1060
    row_h = 56
    n_rows = max(len(left_metrics), len(right_rows))
    pt = 134
    H = pt + n_rows * row_h + 52

    title = "Experiment 06: 3-Tier Enterprise Audit Cascade (CloudTrail • K8s • AI-Agent Traces)"
    subtitle = f"{n_streams} held-out streams ({n_chunks:,} events) • {emb} -> {t1} -> {t2} • T1={int(ca.get('tier1_calls', 0))}, T2={int(ca.get('tier2_calls', 0))}"
    if cfg.get("tier2_fast_screen"):
        subtitle += f" (fast_screen: {int(ca.get('tier2_explain_calls', 0))} explained)"
    if cfg.get("mock"):
        subtitle += " • offline mock"

    out = _svg_open(W, H, title)
    out.append(f'  <text x="32" y="34" font-size="18" font-weight="700" fill="#0f172a">{escape(title)}</text>')
    out.append(f'  <text x="32" y="56" font-size="13" fill="#334155">{escape(subtitle)}</text>')

    # Dedicated legend band above plot
    out.append(f'  <rect x="32" y="68" width="{W - 64}" height="32" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append('  <rect x="48" y="77" width="14" height="14" rx="3" fill="#dc2626"/>')
    out.append(f'  <text x="70" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Stateless Gate ({escape(t1)} on 100% of events)</text>')
    out.append('  <rect x="380" y="77" width="14" height="14" rx="3" fill="#0284c7"/>')
    out.append(f'  <text x="402" y="88" font-size="12.5" font-weight="600" fill="#1e293b">3-Tier Cascade (Stage-0 {escape(emb)} + Tier-1 {escape(t1)} + Tier-2 {escape(t2)})</text>')

    # Left panel: Funnel, Skip, Recall, Precision, Forgetting (0-100%)
    p1_label_x = 222
    p1_bar_x = 232
    p1_bar_w = 230
    out.append('  <rect x="32" y="108" width="504" height="24" rx="5" fill="#f1f5f9"/>')
    out.append('  <text x="284" y="124" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">Skip Rate, Funnel Recall &amp; Quality (0–100%)</text>')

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

    # Right panel: Per-Domain Recall + Compute & Energy
    p2_x = 560
    p2_label_x = p2_x + 166
    p2_bar_x = p2_label_x + 12
    p2_bar_w = 212
    out.append(f'  <rect x="{p2_x}" y="108" width="{W - p2_x - 32}" height="24" rx="5" fill="#f1f5f9"/>')
    out.append(f'  <text x="{p2_x + (W - p2_x - 32) / 2:.1f}" y="124" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">Per-Vertical Recall &amp; M1 Energy Footprint</text>')

    for i, (name, va, vb, unit) in enumerate(right_rows):
        y0 = pt + 10 + i * row_h
        vmax = 100.0 if unit == "%" else max(va, vb, 1e-6)
        wa = max((va / vmax) * p2_bar_w, 4.0)
        wb = max((vb / vmax) * p2_bar_w, 4.0)
        if unit == "":
            fa, fb = f"{int(round(va))}", f"{int(round(vb))}"
        elif unit in ("%", " J", " s"):
            fa, fb = f"{va:.1f}{unit}", f"{vb:.1f}{unit}"
        else:
            fa, fb = f"{va:.2f}{unit}", f"{vb:.2f}{unit}"

        out.append(f'  <text x="{p2_label_x}" y="{y0 + 24}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">{escape(name)}</text>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 2}" width="{p2_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 2}" width="{wa:.1f}" height="18" rx="4" fill="#dc2626"/>')
        out.append(f'  <text x="{p2_bar_x + p2_bar_w + 8}" y="{y0 + 15}" font-size="12" font-weight="600" fill="#991b1b">{escape(fa)}</text>')

        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 24}" width="{p2_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 24}" width="{wb:.1f}" height="18" rx="4" fill="#0284c7"/>')
        out.append(f'  <text x="{p2_bar_x + p2_bar_w + 8}" y="{y0 + 37}" font-size="12" font-weight="700" fill="#0369a1">{escape(fb)}</text>')

    out.append(f'  <text x="32" y="{H - 18}" font-size="12" fill="#475569">Zero domain lexicon • Strict 6-calibration / 18-held-out split • 1-line compliance audit reasons on Tier-2 escalations</text>')
    out.append("</svg>\n")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", default="results/exp06/exp06_report.json")
    ap.add_argument("--out", default="results/exp06/charts/exp06_cascade_overview.svg")
    args = ap.parse_args(argv)

    rep_p = Path(args.report)
    if not rep_p.is_file():
        print(f"ERROR: report not found: {rep_p}", file=sys.stderr)
        return 2
    report = json.loads(rep_p.read_text())
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(build_exp06_cascade_svg(report))
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
