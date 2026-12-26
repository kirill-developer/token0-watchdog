#!/usr/bin/env python3
"""Generate publication-grade SVG charts for not-attention-gate (pure Python stdlib).

Outputs (under results/charts/ by default):
  - comparison_overview.svg: 2-panel comparison of Stateless Gate (Week 1) vs.
    Not-Attention Gate (Week 2) covering recall/filtering metrics (including
    lexical vs. paraphrased subtle violations) and efficiency/context/energy.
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


def build_comparison_overview_svg(
    report: Dict[str, Any],
    power_a: Optional[Dict[str, Any]] = None,
    power_b: Optional[Dict[str, Any]] = None,
) -> str:
    st = report.get("stateless", {})
    na = report.get("not_attention", {})
    cfg = report.get("config", {})
    pa = power_a or report.get("power_stateless") or {}
    pb = power_b or report.get("power_not_attention") or {}

    backend = cfg.get("hash_backend", "lsh")
    mode = cfg.get("mode", "gut-logodds")
    n_streams = st.get("streams_evaluated") or na.get("streams_evaluated") or 0
    n_chunks = st.get("chunks_evaluated") or na.get("chunks_evaluated") or 0

    pct_metrics: List[Tuple[str, float, float]] = [
        ("Noise Drop Rate", float(st.get("noise_drop_rate_pct", 0.0)), float(na.get("noise_drop_rate_pct", 0.0))),
        ("Standard Anomaly Recall", float(st.get("standard_anomaly_recall_pct", 0.0)), float(na.get("standard_anomaly_recall_pct", 0.0))),
        ("Subtle Recall (Overall)", float(st.get("subtle_violation_recall_pct", 0.0)), float(na.get("subtle_violation_recall_pct", 0.0))),
        ("Subtle Recall (Lexical)", float(st.get("subtle_violation_recall_lexical_pct", 0.0)), float(na.get("subtle_violation_recall_lexical_pct", 0.0))),
        ("Subtle Recall (Paraphrased)", float(st.get("subtle_violation_recall_paraphrased_pct", 0.0)), float(na.get("subtle_violation_recall_paraphrased_pct", 0.0))),
        ("Precision", float(st.get("precision_pct", 0.0)), float(na.get("precision_pct", 0.0))),
    ]

    eff_metrics: List[Tuple[str, float, float, str]] = [
        ("Context Dropped (%)", float(st.get("context_bytes_dropped_pct", 0.0)), float(na.get("context_bytes_dropped_pct", 0.0)), "%"),
        ("Escalation Rate (%)", float(st.get("escalation_rate_pct", 0.0)), float(na.get("escalation_rate_pct", 0.0)), "%"),
        ("Avg Latency (ms)", float(st.get("avg_latency_ms_per_chunk", 0.0)), float(na.get("avg_latency_ms_per_chunk", 0.0)), " ms"),
        ("Peak RSS (MB)", float(st.get("peak_rss_mb", 0.0)), float(na.get("peak_rss_mb", 0.0)), " MB"),
    ]

    measured = (
        bool(pa.get("power_measured"))
        and bool(pb.get("power_measured"))
        and pa.get("sample_count", 0) > 0
        and pb.get("sample_count", 0) > 0
    )
    if measured:
        eff_metrics.append(("Avg Power (W)", float(pa.get("avg_power_watts", 0.0)), float(pb.get("avg_power_watts", 0.0)), " W"))
        eff_metrics.append(("Total Energy (J)", float(pa.get("total_energy_joules", 0.0)), float(pb.get("total_energy_joules", 0.0)), " J"))

    W = 1040
    row_h = 56
    n_rows = max(len(pct_metrics), len(eff_metrics))
    pt = 132
    H = pt + n_rows * row_h + 48

    title = "not-attention-gate: Stateless Baseline vs. Stateful Not-Attention Comparison"
    subtitle = f"{n_streams} streams ({n_chunks:,} chunks) • mode={mode} • backend={backend}"
    if cfg.get("mock"):
        subtitle += " • offline mock client"

    out = _svg_open(W, H, title)
    out.append(f'  <text x="32" y="34" font-size="18.5" font-weight="700" fill="#0f172a">{escape(title)}</text>')
    out.append(f'  <text x="32" y="56" font-size="13" fill="#334155">{escape(subtitle)}</text>')

    # Dedicated legend band above both panels
    out.append(f'  <rect x="32" y="68" width="{W - 64}" height="32" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append('  <rect x="48" y="77" width="14" height="14" rx="3" fill="#dc2626"/>')
    out.append('  <text x="70" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Stateless Gate (Week 1 Baseline)</text>')
    out.append('  <rect x="315" y="77" width="14" height="14" rx="3" fill="#0284c7"/>')
    out.append(f'  <text x="337" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Not-Attention Gate (Week 2 • {escape(backend)})</text>')

    # Panel 1 (Left): Detection & Recall (%)
    p1_label_x = 205
    p1_bar_x = 216
    p1_bar_w = 240
    out.append('  <rect x="32" y="108" width="490" height="24" rx="5" fill="#f1f5f9"/>')
    out.append('  <text x="277" y="124" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">Detection &amp; Filtering Quality (0–100%)</text>')

    for i, (name, va, vb) in enumerate(pct_metrics):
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

    # Panel 2 (Right): Context, Latency, RAM & Power
    p2_x = 550
    p2_label_x = p2_x + 152
    p2_bar_x = p2_label_x + 12
    p2_bar_w = 210
    out.append(f'  <rect x="{p2_x}" y="108" width="{W - p2_x - 32}" height="24" rx="5" fill="#f1f5f9"/>')
    out.append(f'  <text x="{p2_x + (W - p2_x - 32) / 2:.1f}" y="124" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">Context, Resource &amp; Power Footprint</text>')

    for i, (name, va, vb, unit) in enumerate(eff_metrics):
        y0 = pt + 10 + i * row_h
        vmax = 100.0 if unit == "%" else max(va, vb, 1e-6)
        wa = max((va / vmax) * p2_bar_w, 4.0) if vmax > 0 else 4.0
        wb = max((vb / vmax) * p2_bar_w, 4.0) if vmax > 0 else 4.0
        dec = 1 if unit in ("%", " MB", " J") else 2
        out.append(f'  <text x="{p2_label_x}" y="{y0 + 24}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">{escape(name)}</text>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 2}" width="{p2_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 2}" width="{wa:.1f}" height="18" rx="4" fill="#dc2626"/>')
        out.append(f'  <text x="{p2_bar_x + p2_bar_w + 8}" y="{y0 + 15}" font-size="12" font-weight="600" fill="#991b1b">{va:.{dec}f}{escape(unit)}</text>')

        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 24}" width="{p2_bar_w}" height="18" rx="4" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_bar_x}" y="{y0 + 24}" width="{wb:.1f}" height="18" rx="4" fill="#0284c7"/>')
        out.append(f'  <text x="{p2_bar_x + p2_bar_w + 8}" y="{y0 + 37}" font-size="12" font-weight="700" fill="#0369a1">{vb:.{dec}f}{escape(unit)}</text>')

    out.append(f'  <text x="32" y="{H - 16}" font-size="12" fill="#475569">Generated by scripts/make_charts.py from results/week2_comparison_report.json</text>')
    out.append("</svg>\n")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", default="results/week2_comparison_report.json")
    ap.add_argument("--power-a", default=None)
    ap.add_argument("--power-b", default=None)
    ap.add_argument("--out-dir", default="results/charts")
    args = ap.parse_args(argv)

    rep_p = Path(args.report)
    if not rep_p.is_file():
        print(f"ERROR: report not found: {rep_p}", file=sys.stderr)
        return 2
    report = json.loads(rep_p.read_text())
    pa = json.loads(Path(args.power_a).read_text()) if args.power_a and Path(args.power_a).is_file() else None
    pb = json.loads(Path(args.power_b).read_text()) if args.power_b and Path(args.power_b).is_file() else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_svg = out_dir / "comparison_overview.svg"
    out_svg.write_text(build_comparison_overview_svg(report, power_a=pa, power_b=pb))
    print(f"wrote {out_svg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
