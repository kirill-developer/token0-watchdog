"""Publication-quality standalone SVG chart builders for Exp 07 benchmark.

Charts produced:
  1. exp07_pareto.svg    - Policy F1 (%) vs. Wall-Clock Runtime (s), Pareto frontier, leader lines.
  2. exp07_breakdown.svg - Grouped bars (Lexical Recall, Paraphrase Recall, Hard-Neg FPR) with exact values.
  3. exp07_ablation.svg  - 2-panel horizontal comparison of the two key ablations (Token-0 vs CoT; No-T1 vs Full).

CLI:
    python3 -m benchmarks.text.make_exp07_charts \
      --report benchmarks/results/exp07/exp07_report.json \
      --out-dir benchmarks/results/exp07
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_ATTRIBUTION = "Kirill Izmikov · github.com/kirill-developer/token0-watchdog"

_PALETTE = {
    "sigma_regex": "#2563eb",
    "bm25_lexical": "#7c3aed",
    "embedding_only": "#0d9488",
    "policy_prompted_e2b": "#d97706",
    "policy_prompted_e4b": "#dc2626",
    "nonattention_cascade": "#16a34a",
    "cascade_no_tier1": "#15803d",
    "cascade_tier2_cot": "#65a30d",
}

_SHORT_LABELS = {
    "sigma_regex": "Sigma/Regex",
    "bm25_lexical": "BM25",
    "embedding_only": "Embed-Only",
    "policy_prompted_e2b": "Prompted e2b",
    "policy_prompted_e4b": "Prompted e4b",
    "nonattention_cascade": "Cascade (T0)",
    "cascade_no_tier1": "Cascade (No T1)",
    "cascade_tier2_cot": "Cascade (T2 CoT)",
}

_TWO_LINE_LABELS = {
    "sigma_regex": ("Sigma /", "Regex"),
    "bm25_lexical": ("BM25", "Lexical"),
    "embedding_only": ("Embed-", "Only"),
    "policy_prompted_e2b": ("Prompted", "e2b (KV)"),
    "policy_prompted_e4b": ("Prompted", "e4b (KV)"),
    "nonattention_cascade": ("Cascade", "Full (T0)"),
    "cascade_no_tier1": ("Cascade", "No Tier-1"),
    "cascade_tier2_cot": ("Cascade", "T2 CoT"),
}


def _nice_step(max_val: float, target_ticks: int = 5) -> float:
    if max_val <= 0:
        return 1.0
    raw = max_val / max(1, target_ticks)
    mag = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if max_val / step <= target_ticks + 1:
            return step
    return 10.0 * mag


def _fmt_sec(sec: float) -> str:
    if sec < 1.0:
        return f"{sec:.2f}s"
    if sec < 10.0:
        return f"{sec:.1f}s"
    return f"{int(round(sec)):,}s"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _pareto_frontier(points: Sequence[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Return non-dominated points maximizing y (F1) and minimizing x (wall-clock seconds)."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float, str]] = []
    best_y = -1.0
    for x, y, k in ordered:
        if y > best_y:
            frontier.append((x, y, k))
            best_y = y
    return frontier


def build_exp07_pareto_svg(
    results: Mapping[str, Mapping[str, Any]],
    *,
    is_mock: bool = False,
    attribution: str = DEFAULT_ATTRIBUTION,
) -> str:
    """SVG scatter: Policy F1 (%) vs. Wall-Clock Runtime (s) with Pareto frontier & callouts."""
    w, h = 920, 512
    ml, mr, mt, mb = 74, 34, 72, 76
    pw, ph = w - ml - mr, h - mt - mb

    max_wall = max((float(m.get("wall_clock_sec", 0.0)) for m in results.values()), default=10.0)
    step = _nice_step(max(1.0, max_wall * 1.06), target_ticks=5)
    x_max = math.ceil((max(1.0, max_wall * 1.06)) / step) * step

    def _x(sec: float) -> float:
        return ml + (max(0.0, sec) / x_max) * pw

    def _y(f1: float) -> float:
        return mt + (1.0 - max(0.0, min(100.0, f1)) / 100.0) * ph

    mock_tag = " (MOCK - CI ONLY)" if is_mock else ""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10"/>',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" fill="none" stroke="#e2e8f0" stroke-width="1" rx="10"/>',
        f'<text x="{ml}" y="32" font-size="18" font-weight="700" fill="#0f172a">'
        f'Policy F1 vs. Wall-Clock Runtime{mock_tag}</text>',
        f'<text x="{ml}" y="52" font-size="12" fill="#475569">'
        'Exp 07 held-out test split (n = 1,500 events, 10 policies) · Top-left is better · '
        'Dashed line shows Pareto frontier</text>',
    ]

    # Subtle shaded "optimal quadrant" hint in top-left
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw * 0.24:.1f}" height="{ph * 0.30:.1f}" fill="#f0fdf4" opacity="0.65"/>')
    parts.append(f'<text x="{ml + 10}" y="{mt + 18}" font-size="10.5" font-weight="600" fill="#15803d">Ideal zone (high F1, fast)</text>')

    # Gridlines & Y ticks
    for yv in (0, 20, 40, 60, 80, 100):
        yy = _y(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 10}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="#475569">{yv}%</text>')

    # Clean round X ticks
    tick = 0.0
    while tick <= x_max + 1e-6:
        xx = _x(tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#f1f5f9" stroke-width="1"/>')
        tick_lbl = f"{int(round(tick)):,}s" if step >= 1 else f"{tick:.2f}s"
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 20}" font-size="11" text-anchor="middle" fill="#475569">{tick_lbl}</text>')
        tick += step

    # Axes
    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155" stroke-width="1.4"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#334155" stroke-width="1.4"/>')
    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{mt + ph + 44}" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e293b">Wall-Clock Runtime on Apple M1 (seconds)</text>')
    parts.append(f'<text x="22" y="{mt + ph / 2:.1f}" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e293b" transform="rotate(-90 22 {mt + ph / 2:.1f})">Strict Policy-Violation F1 (%)</text>')

    # Pareto frontier line
    pts = [
        (float(m.get("wall_clock_sec", 0.0)), float(m.get("policy_f1_pct", 0.0)), k)
        for k, m in results.items()
    ]
    frontier = _pareto_frontier(pts)
    if len(frontier) >= 2:
        d = " ".join(f"{'M' if i == 0 else 'L'} {_x(px):.1f} {_y(py):.1f}" for i, (px, py, _) in enumerate(frontier))
        parts.append(f'<path d="{d}" fill="none" stroke="#15803d" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.75"/>')

    # Hand-tuned collision-free callout offsets (dx, dy, anchor) for real Exp 07 geometry;
    # falls back cleanly for arbitrary/mock layouts.
    preset_offsets: dict[str, tuple[float, float, str]] = {
        "sigma_regex": (24, -12, "start"),
        "bm25_lexical": (26, -16, "start"),
        "embedding_only": (26, 26, "start"),
        "policy_prompted_e2b": (-18, 48, "start"),
        "policy_prompted_e4b": (20, -34, "start"),
        "nonattention_cascade": (26, 36, "start"),
        "cascade_no_tier1": (16, -42, "start"),
        "cascade_tier2_cot": (-26, -24, "end"),
    }

    # Draw callout boxes & leader lines first (behind dots)
    box_w_default = 186
    box_h = 34
    placed_boxes: list[tuple[float, float, float, float]] = []

    def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return not (a[2] + 6 < b[0] or a[0] > b[2] + 6 or a[3] + 5 < b[1] or a[1] > b[3] + 5)

    for key, m in results.items():
        wall = float(m.get("wall_clock_sec", 0.0))
        f1 = float(m.get("policy_f1_pct", 0.0))
        calls = int(m.get("true_http_llm_calls", 0))
        cx, cy = _x(wall), _y(f1)
        color = _PALETTE.get(key, "#334155")
        short = _SHORT_LABELS.get(key, key)
        line1 = f"{short} · {f1:.1f}% F1"
        line2 = f"{_fmt_sec(wall)} · {calls:,} calls"
        bw = max(box_w_default, int(max(len(line1), len(line2)) * 6.5) + 20)

        dx, dy, anchor = preset_offsets.get(key, (18, -22, "start"))
        if is_mock:
            # Spread mock labels cleanly when wall_clock_sec clusters near 0
            idx = list(results.keys()).index(key)
            bx = ml + 22 + (idx % 3) * 235
            by = mt + 36 + (idx // 3) * 58
        else:
            bx = cx + dx if anchor == "start" else cx + dx - bw
            by = cy + dy - box_h / 2
            bx = max(ml + 8, min(ml + pw - bw - 6, bx))
            by = max(mt + 8, min(mt + ph - box_h - 8, by))
            # Nudge vertically if overlapping any previously placed box
            step_nudge = 0
            while any(_overlaps((bx, by, bx + bw, by + box_h), pb) for pb in placed_boxes) and step_nudge < 10:
                by += (box_h + 7) if (by + box_h + 44 < mt + ph) else -(box_h + 7)
                step_nudge += 1

        placed_boxes.append((bx, by, bx + bw, by + box_h))
        # Leader line target: closest horizontal edge of callout box
        lx = bx if cx < bx else (bx + bw if cx > bx + bw else bx + bw / 2)
        ly = max(by + 6, min(by + box_h - 6, cy))
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" '
            f'stroke="{color}" stroke-width="1.2" opacity="0.65"/>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{box_h}" '
            f'fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1" rx="5"/>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="4" height="{box_h}" fill="{color}" rx="2"/>'
        )
        parts.append(
            f'<text x="{bx + 10:.1f}" y="{by + 14:.1f}" font-size="11" font-weight="700" fill="#0f172a">'
            f'{html.escape(line1)}</text>'
        )
        parts.append(
            f'<text x="{bx + 10:.1f}" y="{by + 27:.1f}" font-size="10" fill="#475569">'
            f'{html.escape(line2)}</text>'
        )

    # Data dots on top of lines
    frontier_keys = {k for _, _, k in frontier}
    for key, m in results.items():
        wall = float(m.get("wall_clock_sec", 0.0))
        f1 = float(m.get("policy_f1_pct", 0.0))
        cx, cy = _x(wall), _y(f1)
        color = _PALETTE.get(key, "#334155")
        r = 7.5 if key in frontier_keys else 6.0
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="2"/>')

    if attribution:
        parts.append(
            f'<text x="{w - 20}" y="{h - 14}" font-size="10" text-anchor="end" fill="#64748b">'
            f'{html.escape(attribution)}</text>'
        )

    parts.append("</svg>\n")
    return "\n".join(parts)


def build_exp07_breakdown_svg(
    results: Mapping[str, Mapping[str, Any]],
    order: Sequence[str] | None = None,
    *,
    is_mock: bool = False,
    attribution: str = DEFAULT_ATTRIBUTION,
) -> str:
    """Grouped bar chart with family bands, exact bar % labels, and crisp 2-line X labels."""
    default_order = [
        "sigma_regex",
        "bm25_lexical",
        "embedding_only",
        "policy_prompted_e2b",
        "policy_prompted_e4b",
        "nonattention_cascade",
        "cascade_no_tier1",
        "cascade_tier2_cot",
    ]
    keys = [k for k in (order or default_order) if k in results]
    for k in results:
        if k not in keys:
            keys.append(k)

    w, h = 980, 480
    ml, mr, mt, mb = 60, 28, 104, 68
    pw, ph = w - ml - mr, h - mt - mb

    def _y(val: float) -> float:
        return mt + (1.0 - max(0.0, min(100.0, val)) / 100.0) * ph

    mock_tag = " (MOCK - CI ONLY)" if is_mock else ""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10"/>',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" fill="none" stroke="#e2e8f0" stroke-width="1" rx="10"/>',
        f'<text x="{ml}" y="32" font-size="18" font-weight="700" fill="#0f172a">'
        f'Lexical Recall vs. Paraphrase Recall vs. Hard-Negative FPR{mock_tag}</text>',
        f'<text x="{ml}" y="52" font-size="12" fill="#475569">'
        'Exp 07 held-out test split: 37 lexical violations · 63 zero-overlap paraphrases · 100 hard negatives (benign near-misses)</text>',
        # Legend row
        f'<rect x="{ml}" y="64" width="12" height="10" fill="#2563eb" rx="2"/>'
        f'<text x="{ml + 17}" y="73" font-size="11.5" font-weight="500" fill="#1e293b">Lexical Recall (higher better)</text>',
        f'<rect x="{ml + 215}" y="64" width="12" height="10" fill="#16a34a" rx="2"/>'
        f'<text x="{ml + 232}" y="73" font-size="11.5" font-weight="500" fill="#1e293b">Paraphrase Recall (higher better)</text>',
        f'<rect x="{ml + 455}" y="64" width="12" height="10" fill="#dc2626" rx="2"/>'
        f'<text x="{ml + 472}" y="73" font-size="11.5" font-weight="500" fill="#1e293b">Hard-Negative FPR (lower better)</text>',
    ]

    group_w = pw / max(1, len(keys))

    # Tinted family background bands
    families = [
        ("0-LLM Baselines", {"sigma_regex", "bm25_lexical", "embedding_only"}, "#f8fafc"),
        ("KV-Cached LLMs (All 10 Policies)", {"policy_prompted_e2b", "policy_prompted_e4b"}, "#fffbeb"),
        ("NonAttention Cascades", {"nonattention_cascade", "cascade_no_tier1", "cascade_tier2_cot"}, "#f0fdf4"),
    ]
    for fam_title, fam_keys, bg in families:
        indices = [i for i, k in enumerate(keys) if k in fam_keys]
        if not indices:
            continue
        x0 = ml + min(indices) * group_w + 2
        x1 = ml + (max(indices) + 1) * group_w - 2
        parts.append(f'<rect x="{x0:.1f}" y="{mt - 18}" width="{x1 - x0:.1f}" height="{ph + 18}" fill="{bg}" rx="6"/>')
        parts.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{mt - 4}" font-size="10.5" font-weight="700" '
            f'text-anchor="middle" fill="#475569">{html.escape(fam_title)}</text>'
        )

    # Horizontal gridlines
    for yv in (0, 25, 50, 75, 100):
        yy = _y(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + pw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="0.8" opacity="0.7"/>')
        parts.append(f'<text x="{ml - 9}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="#475569">{yv}%</text>')

    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#334155" stroke-width="1.3"/>')

    bar_w = min(24.0, max(12.0, (group_w - 22.0) / 3.0))
    colors = ["#2563eb", "#16a34a", "#dc2626"]
    fields = ["lexical_recall_pct", "paraphrase_recall_pct", "hard_negative_fpr_pct"]

    for gi, key in enumerate(keys):
        m = results[key]
        gx = ml + gi * group_w + (group_w - 3 * bar_w) / 2.0
        for bi, (fld, col) in enumerate(zip(fields, colors)):
            val = float(m.get(fld, 0.0))
            bx = gx + bi * bar_w
            by = _y(val)
            bh = max(0.0, mt + ph - by)
            if bh > 0:
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            else:
                parts.append(f'<rect x="{bx:.1f}" y="{mt + ph - 1.5:.1f}" width="{bar_w - 2:.1f}" height="1.5" fill="{col}" opacity="0.45"/>')
            val_txt = f"{int(round(val))}"
            label_y = max(mt + 11, by - 4) if val < 94 else by - 4
            parts.append(
                f'<text x="{bx + (bar_w - 2) / 2:.1f}" y="{label_y:.1f}" font-size="9" '
                f'font-weight="600" text-anchor="middle" fill="#1e293b">{val_txt}</text>'
            )

        lx = ml + gi * group_w + group_w / 2.0
        l1, l2 = _TWO_LINE_LABELS.get(key, (_SHORT_LABELS.get(key, key), ""))
        parts.append(f'<text x="{lx:.1f}" y="{mt + ph + 19}" font-size="11" font-weight="600" text-anchor="middle" fill="#0f172a">{html.escape(l1)}</text>')
        if l2:
            parts.append(f'<text x="{lx:.1f}" y="{mt + ph + 33}" font-size="10.5" text-anchor="middle" fill="#475569">{html.escape(l2)}</text>')

    parts.append(f'<text x="{ml}" y="{h - 12}" font-size="10.5" text-anchor="start" fill="#64748b">Bar labels show rounded percentages (%)</text>')
    if attribution:
        parts.append(
            f'<text x="{w - 28}" y="{h - 12}" font-size="10" text-anchor="end" fill="#64748b">'
            f'{html.escape(attribution)}</text>'
        )
    parts.append("</svg>\n")
    return "\n".join(parts)


def _draw_ablation_panel(
    parts: list[str],
    *,
    x0: float,
    y0: float,
    panel_w: float,
    title: str,
    subtitle: str,
    label_a: str,
    label_b: str,
    color_a: str,
    color_b: str,
    rows: Sequence[tuple[str, float, float, str, str, str]],
) -> None:
    """Render one horizontal paired-bar ablation panel.

    Each row: (metric_name, val_a, val_b, fmt_a, fmt_b, badge_text).
    """
    parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{panel_w:.1f}" height="296" fill="#f8fafc" stroke="#e2e8f0" rx="8"/>')
    parts.append(f'<text x="{x0 + 16:.1f}" y="{y0 + 25:.1f}" font-size="13.5" font-weight="700" fill="#0f172a">{html.escape(title)}</text>')
    parts.append(f'<text x="{x0 + 16:.1f}" y="{y0 + 42:.1f}" font-size="10.5" fill="#475569">{html.escape(subtitle)}</text>')

    # Mini legend
    parts.append(f'<rect x="{x0 + 16:.1f}" y="{y0 + 54:.1f}" width="10" height="9" fill="{color_a}" rx="2"/>')
    parts.append(f'<text x="{x0 + 30:.1f}" y="{y0 + 62:.1f}" font-size="10.5" font-weight="600" fill="#0f172a">{html.escape(label_a)}</text>')
    parts.append(f'<rect x="{x0 + 160:.1f}" y="{y0 + 54:.1f}" width="10" height="9" fill="{color_b}" rx="2"/>')
    parts.append(f'<text x="{x0 + 174:.1f}" y="{y0 + 62:.1f}" font-size="10.5" font-weight="600" fill="#475569">{html.escape(label_b)}</text>')

    bar_x = x0 + 16
    bar_max_w = panel_w - 152
    row_y = y0 + 82
    row_step = 48 if len(rows) <= 4 else 41

    for metric, va, vb, fa, fb, badge in rows:
        denom = max(va, vb, 1e-9)
        wa = (va / denom) * bar_max_w
        wb = (vb / denom) * bar_max_w
        parts.append(f'<text x="{bar_x:.1f}" y="{row_y:.1f}" font-size="10.5" font-weight="600" fill="#1e293b">{html.escape(metric)}</text>')
        if badge:
            parts.append(
                f'<text x="{x0 + panel_w - 16:.1f}" y="{row_y:.1f}" font-size="10" font-weight="700" '
                f'text-anchor="end" fill="#15803d">{html.escape(badge)}</text>'
            )
        # Bar A
        parts.append(f'<rect x="{bar_x:.1f}" y="{row_y + 5:.1f}" width="{max(2.0, wa):.1f}" height="10" fill="{color_a}" rx="2"/>')
        parts.append(f'<text x="{bar_x + max(2.0, wa) + 6:.1f}" y="{row_y + 13.5:.1f}" font-size="9.5" font-weight="600" fill="#0f172a">{html.escape(fa)}</text>')
        # Bar B
        parts.append(f'<rect x="{bar_x:.1f}" y="{row_y + 18:.1f}" width="{max(2.0, wb):.1f}" height="10" fill="{color_b}" rx="2"/>')
        parts.append(f'<text x="{bar_x + max(2.0, wb) + 6:.1f}" y="{row_y + 26.5:.1f}" font-size="9.5" fill="#475569">{html.escape(fb)}</text>')
        row_y += row_step


def build_exp07_ablation_svg(
    results: Mapping[str, Mapping[str, Any]],
    *,
    is_mock: bool = False,
    attribution: str = DEFAULT_ATTRIBUTION,
) -> str:
    """2-panel side-by-side ablation SVG: (A) Token-0 vs CoT, (B) Dropping Tier-1 vs Full."""
    w, h = 960, 412
    mock_tag = " (MOCK - CI ONLY)" if is_mock else ""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10"/>',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" fill="none" stroke="#e2e8f0" stroke-width="1" rx="10"/>',
        f'<text x="24" y="32" font-size="18" font-weight="700" fill="#0f172a">'
        f'Exp 07 Ablations: What Actually Helped vs. What Hurt{mock_tag}</text>',
        '<text x="24" y="52" font-size="12" fill="#475569">'
        'Each row is normalized independently so both speed/token drops and accuracy gains read clearly at a glance.</text>',
    ]

    full = results.get("nonattention_cascade")
    cot = results.get("cascade_tier2_cot")
    no_t1 = results.get("cascade_no_tier1")
    e4b = results.get("policy_prompted_e4b")

    if full and cot:
        w_a, w_b = float(full["wall_clock_sec"]), float(cot["wall_clock_sec"])
        speed_badge = f"{w_b / w_a:.2f}× faster" if w_a > 0 else ""
        p50_a, p50_b = float(full["p50_latency_ms"]), float(cot["p50_latency_ms"])
        p50_badge = f"{p50_b / p50_a:.1f}× faster" if p50_a > 0 else ""
        ct_a, ct_b = int(full["total_completion_tokens"]), int(cot["total_completion_tokens"])
        ct_badge = f"{(ct_a - ct_b) / ct_b * 100:.1f}%" if ct_b > 0 else ""
        hn_a, hn_b = float(full["hard_negative_fpr_pct"]), float(cot["hard_negative_fpr_pct"])
        f1_a, f1_b = float(full["policy_f1_pct"]), float(cot["policy_f1_pct"])

        _draw_ablation_panel(
            parts,
            x0=24,
            y0=72,
            panel_w=444,
            title="A. Cognitive Inhibition (Token-0 vs. CoT)",
            subtitle="Same cascade; only Tier-2 screening mode changes",
            label_a="Cascade (T0)",
            label_b="Cascade (T2 CoT)",
            color_a="#16a34a",
            color_b="#94a3b8",
            rows=[
                ("Wall-Clock Runtime", w_a, w_b, _fmt_sec(w_a), _fmt_sec(w_b), speed_badge),
                ("p50 Latency", p50_a, p50_b, f"{p50_a:.0f} ms", f"{p50_b:.0f} ms", p50_badge),
                ("Completion Tokens", float(ct_a), float(ct_b), _fmt_tokens(ct_a), _fmt_tokens(ct_b), ct_badge),
                ("Hard-Negative FPR (lower better)", hn_a, hn_b, f"{hn_a:.1f}%", f"{hn_b:.1f}%", f"{hn_a - hn_b:+.1f} pp"),
                ("Strict Policy F1", f1_a, f1_b, f"{f1_a:.1f}%", f"{f1_b:.1f}%", f"{f1_a - f1_b:+.1f} pp"),
            ],
        )
    else:
        parts.append('<rect x="24" y="72" width="444" height="296" fill="#f8fafc" stroke="#e2e8f0" rx="8"/>')
        parts.append('<text x="246" y="220" font-size="12" text-anchor="middle" fill="#64748b">Ablation A skipped (--skip-ablations)</text>')

    if full and no_t1:
        attr_a, attr_b = float(no_t1["policy_attribution_accuracy_pct"]), float(full["policy_attribution_accuracy_pct"])
        calls_a, calls_b = int(no_t1["true_http_llm_calls"]), int(full["true_http_llm_calls"])
        calls_badge = f"{(calls_a - calls_b) / calls_b * 100:.1f}%" if calls_b > 0 else ""
        pt_a, pt_b = int(no_t1["total_prompt_tokens"]), int(full["total_prompt_tokens"])
        ref_pt = int(e4b["total_prompt_tokens"]) if e4b else pt_b
        pt_badge = f"{(pt_a - ref_pt) / ref_pt * 100:.1f}% vs e4b" if e4b and ref_pt > 0 else ""
        f1_a, f1_b = float(no_t1["policy_f1_pct"]), float(full["policy_f1_pct"])

        _draw_ablation_panel(
            parts,
            x0=492,
            y0=72,
            panel_w=444,
            title="B. Dropping Tier-1 (No-T1 vs. Full Cascade)",
            subtitle="Removing the policy-blind gemma4:e2b gate helped every metric",
            label_a="Cascade (No T1)",
            label_b="Cascade (Full T0)",
            color_a="#15803d",
            color_b="#94a3b8",
            rows=[
                ("Policy Attribution Accuracy", attr_a, attr_b, f"{attr_a:.1f}%", f"{attr_b:.1f}%", f"{attr_a - attr_b:+.1f} pp"),
                ("True HTTP LLM Calls", float(calls_a), float(calls_b), f"{calls_a:,}", f"{calls_b:,}", calls_badge),
                ("Prompt Tokens", float(pt_a), float(pt_b), _fmt_tokens(pt_a), _fmt_tokens(pt_b), pt_badge),
                ("Strict Policy F1", f1_a, f1_b, f"{f1_a:.1f}%", f"{f1_b:.1f}%", f"{f1_a - f1_b:+.1f} pp"),
            ],
        )
    else:
        parts.append('<rect x="492" y="72" width="444" height="296" fill="#f8fafc" stroke="#e2e8f0" rx="8"/>')
        parts.append('<text x="714" y="220" font-size="12" text-anchor="middle" fill="#64748b">Ablation B skipped (--skip-ablations)</text>')

    if attribution:
        parts.append(
            f'<text x="{w - 24}" y="{h - 14}" font-size="10" text-anchor="end" fill="#64748b">'
            f'{html.escape(attribution)}</text>'
        )

    parts.append("</svg>\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate Exp 07 SVG charts from a saved report JSON.")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--attribution", type=str, default=DEFAULT_ATTRIBUTION)
    args = ap.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    is_mock = bool(report.get("repro_manifest", {}).get("mock", False))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "exp07_pareto.svg").write_text(
        build_exp07_pareto_svg(metrics, is_mock=is_mock, attribution=args.attribution), encoding="utf-8"
    )
    (args.out_dir / "exp07_breakdown.svg").write_text(
        build_exp07_breakdown_svg(metrics, is_mock=is_mock, attribution=args.attribution), encoding="utf-8"
    )
    (args.out_dir / "exp07_ablation.svg").write_text(
        build_exp07_ablation_svg(metrics, is_mock=is_mock, attribution=args.attribution), encoding="utf-8"
    )
    print(f"Wrote 3 SVGs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
