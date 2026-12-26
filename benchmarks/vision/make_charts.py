#!/usr/bin/env python3
"""Generate publication-grade SVG charts for Experiments 01, 02 & 03 (pure Python stdlib).

Designed for crisp readability in both light and dark Markdown viewers:
  - Solid #ffffff rounded card background with subtle #cbd5e1 border
  - High-contrast #1e293b dark typography (>= 12 px)
  - Legends placed in dedicated header bands outside plot regions
  - Zero overlapping labels or colliding callouts

Outputs (under experiments/charts/):
  - exp01_power_timeline.svg
  - exp01_ab_comparison.svg
  - exp02_gut_salience.svg
  - exp03_master_progression.svg
  - exp03_power_timeline.svg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Sequence, Tuple
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import power_macos as bench_power  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
EXP03_DIR = RESULTS_DIR / "exp03"
CHARTS_DIR = REPO_ROOT / "experiments" / "charts"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _svg_open(w: int, h: int, title: str) -> List[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">',
        f"  <title>{escape(title)}</title>",
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" rx="10"/>',
        f'  <style>text {{ font-family: {FONT}; }}</style>',
    ]


def _load_power_series(raw_txt: Path) -> List[Tuple[float, float]]:
    samples = bench_power.parse_powermetrics(raw_txt.read_text(errors="replace"))
    t = 0.0
    pts: List[Tuple[float, float]] = []
    for s in samples:
        dt = (s.get("interval_ms") or 1000.0) / 1000.0
        t += dt
        pts.append((t, s["power_mw"] / 1000.0))
    return pts


def _downsample(pts: Sequence[Tuple[float, float]], bin_sec: float = 3.0) -> List[Tuple[float, float]]:
    if not pts or bin_sec <= 0:
        return list(pts)
    out: List[Tuple[float, float]] = []
    bt: List[float] = []
    bw: List[float] = []
    start_t = pts[0][0]
    for t, w in pts:
        if t - start_t >= bin_sec and bt:
            out.append((sum(bt) / len(bt), sum(bw) / len(bw)))
            bt, bw = [], []
            start_t = t
        bt.append(t)
        bw.append(w)
    if bt:
        out.append((sum(bt) / len(bt), sum(bw) / len(bw)))
    return out


def _render_power_timeline(
    out_path: Path,
    title: str,
    subtitle: str,
    pa: dict,
    pb: dict,
    pts_a: Sequence[Tuple[float, float]],
    pts_b: Sequence[Tuple[float, float]],
    max_t: float,
    x_step: int,
    energy_delta_label: str,
    idle_label: str,
) -> None:
    W, H = 980, 490
    pl, pr, pt, pb_m = 78, 36, 118, 66
    cw, ch = W - pl - pr, H - pt - pb_m
    max_w = 11.0

    def sx(t: float) -> float:
        return pl + (t / max_t) * cw

    def sy(w: float) -> float:
        return pt + ch - (w / max_w) * ch

    out = _svg_open(W, H, title)
    out.append(f'  <text x="{pl}" y="34" font-size="18" font-weight="700" fill="#0f172a">{escape(title)}</text>')
    out.append(f'  <text x="{pl}" y="56" font-size="13" fill="#334155">{escape(subtitle)}</text>')

    # Dedicated legend bar ABOVE the plot region (y=68..98)
    out.append(f'  <rect x="{pl}" y="68" width="{cw}" height="32" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'  <line x1="{pl + 14}" y1="84" x2="{pl + 38}" y2="84" stroke="#dc2626" stroke-width="3"/>')
    out.append(f'  <text x="{pl + 46}" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Baseline (--gate off): {pa["total_energy_joules"]:,.1f} J • avg {pa["avg_power_watts"]:.2f} W • {pa["elapsed_sec"]:.1f} s</text>')
    lx2 = pl + 430
    out.append(f'  <line x1="{lx2}" y1="84" x2="{lx2 + 24}" y2="84" stroke="#0284c7" stroke-width="3"/>')
    out.append(f'  <text x="{lx2 + 32}" y="88" font-size="12.5" font-weight="600" fill="#1e293b">Not-Attention (--gate on): {pb["total_energy_joules"]:,.1f} J • avg {pb["avg_power_watts"]:.2f} W • {pb["elapsed_sec"]:.1f} s</text>')

    # Gridlines & ticks
    for yv in (0, 2, 4, 6, 8, 10):
        y = sy(yv)
        out.append(f'  <line x1="{pl}" y1="{y:.1f}" x2="{W - pr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'  <text x="{pl - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#334155">{yv} W</text>')

    xv = 0
    while xv <= max_t:
        x = sx(xv)
        out.append(f'  <line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt + ch}" stroke="#f1f5f9" stroke-width="1"/>')
        out.append(f'  <text x="{x:.1f}" y="{pt + ch + 20}" text-anchor="middle" font-size="12" fill="#334155">{xv}s</text>')
        xv += x_step

    def poly_pts(pts: Sequence[Tuple[float, float]]) -> str:
        return " ".join(f"{sx(t):.1f},{sy(w):.1f}" for t, w in pts)

    if pts_a:
        area_a = f"{sx(pts_a[0][0]):.1f},{sy(0):.1f} " + poly_pts(pts_a) + f" {sx(pts_a[-1][0]):.1f},{sy(0):.1f}"
        out.append(f'  <polygon points="{area_a}" fill="#ef4444" fill-opacity="0.12"/>')
        out.append(f'  <polyline points="{poly_pts(pts_a)}" fill="none" stroke="#dc2626" stroke-width="2.0" stroke-linejoin="round"/>')
    if pts_b:
        area_b = f"{sx(pts_b[0][0]):.1f},{sy(0):.1f} " + poly_pts(pts_b) + f" {sx(pts_b[-1][0]):.1f},{sy(0):.1f}"
        out.append(f'  <polygon points="{area_b}" fill="#0ea5e9" fill-opacity="0.22"/>')
        out.append(f'  <polyline points="{poly_pts(pts_b)}" fill="none" stroke="#0284c7" stroke-width="2.4" stroke-linejoin="round"/>')

    # Min power floor reference lines (placed cleanly without collisions)
    y_min_a = sy(pa["min_power_watts"])
    y_min_b = sy(pb["min_power_watts"])
    out.append(f'  <line x1="{pl}" y1="{y_min_a:.1f}" x2="{W - pr}" y2="{y_min_a:.1f}" stroke="#b91c1c" stroke-width="1.3" stroke-dasharray="6,4"/>')
    out.append(f'  <rect x="{W - pr - 252}" y="{y_min_a - 22:.1f}" width="248" height="20" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#fca5a5" stroke-width="1"/>')
    out.append(f'  <text x="{W - pr - 128}" y="{y_min_a - 8:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#991b1b">Baseline floor: {pa["min_power_watts"]:.2f} W</text>')

    out.append(f'  <line x1="{pl}" y1="{y_min_b:.1f}" x2="{W - pr}" y2="{y_min_b:.1f}" stroke="#0369a1" stroke-width="1.3" stroke-dasharray="6,4"/>')
    out.append(f'  <rect x="{W - pr - 292}" y="{y_min_b - 22:.1f}" width="288" height="20" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#7dd3fc" stroke-width="1"/>')
    out.append(f'  <text x="{W - pr - 148}" y="{y_min_b - 8:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#0369a1">{escape(idle_label)}</text>')

    # Run B finish marker + summary pill in upper-right clear zone
    xb_end = sx(pb["elapsed_sec"])
    out.append(f'  <line x1="{xb_end:.1f}" y1="{pt}" x2="{xb_end:.1f}" y2="{pt + ch}" stroke="#0284c7" stroke-width="1.4" stroke-dasharray="4,4"/>')
    lbl_x = min(xb_end + 8, W - pr - 260)
    out.append(f'  <rect x="{lbl_x:.1f}" y="{pt + 8}" width="150" height="24" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1"/>')
    out.append(f'  <text x="{lbl_x + 75:.1f}" y="{pt + 24}" text-anchor="middle" font-size="12" font-weight="700" fill="#0369a1">Run B done ({pb["elapsed_sec"]:.0f}s)</text>')

    out.append(f'  <rect x="{W - pr - 254}" y="{pt + 8}" width="250" height="30" rx="6" fill="#dcfce7" stroke="#16a34a" stroke-width="1.2"/>')
    out.append(f'  <text x="{W - pr - 129}" y="{pt + 27}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#15803d">{escape(energy_delta_label)}</text>')

    # Axes & labels
    out.append(f'  <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ch}" stroke="#475569" stroke-width="1.3"/>')
    out.append(f'  <line x1="{pl}" y1="{pt + ch}" x2="{W - pr}" y2="{pt + ch}" stroke="#475569" stroke-width="1.3"/>')
    out.append(f'  <text x="{pl + cw / 2:.1f}" y="{H - 18}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Wall-Clock Time (seconds)</text>')
    out.append(f'  <text x="22" y="{pt + ch / 2:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b" transform="rotate(-90 22 {pt + ch / 2:.1f})">Combined SoC Power (Watts)</text>')
    out.append("</svg>\n")
    out_path.write_text("\n".join(out))


def make_exp01_power_timeline(out_path: Path) -> None:
    pa = json.loads((RESULTS_DIR / "power_a.json").read_text())
    pb = json.loads((RESULTS_DIR / "power_b.json").read_text())
    pts_a = _downsample(_load_power_series(RESULTS_DIR / "power_a.powermetrics.txt"), bin_sec=4.0)
    pts_b = _downsample(_load_power_series(RESULTS_DIR / "power_b.powermetrics.txt"), bin_sec=2.0)
    _render_power_timeline(
        out_path=out_path,
        title="Experiment 01: Apple M1 SoC Power Timeline (Binary CoT Mode)",
        subtitle="120 synthetic 1-fps frames • Gemma 4 e2b (Ollama) • powermetrics CPU+GPU+ANE @ 1000 ms",
        pa=pa,
        pb=pb,
        pts_a=pts_a,
        pts_b=pts_b,
        max_t=1600.0,
        x_step=200,
        energy_delta_label="-67.9% Energy (6,663 J → 2,141 J)",
        idle_label=f"Gated idle floor: {pb['min_power_watts']:.2f} W (idle rest)",
    )


def make_exp03_power_timeline(out_path: Path) -> None:
    pa = json.loads((EXP03_DIR / "power_a.json").read_text())
    pb = json.loads((EXP03_DIR / "power_b.json").read_text())
    pts_a = _downsample(_load_power_series(EXP03_DIR / "power_a.powermetrics.txt"), bin_sec=1.5)
    pts_b = _downsample(_load_power_series(EXP03_DIR / "power_b.powermetrics.txt"), bin_sec=1.0)
    _render_power_timeline(
        out_path=out_path,
        title="Experiment 03: Apple M1 SoC Power Timeline (Token-0 Gut Log-Odds Mode)",
        subtitle="120 synthetic 1-fps frames • Gemma 4 e2b num_predict=1 (threshold -2.5) • 2/2 Events • 88% Frame Recall • 0 FP",
        pa=pa,
        pb=pb,
        pts_a=pts_a,
        pts_b=pts_b,
        max_t=210.0,
        x_step=30,
        energy_delta_label="-63.4% Energy (961 J → 352 J)",
        idle_label=f"Gated idle floor: {pb['min_power_watts']:.2f} W (idle rest)",
    )


def make_exp01_ab_comparison(out_path: Path) -> None:
    pa = json.loads((RESULTS_DIR / "power_a.json").read_text())
    pb = json.loads((RESULTS_DIR / "power_b.json").read_text())
    ra = json.loads((RESULTS_DIR / "run_a_baseline.json").read_text())
    rb = json.loads((RESULTS_DIR / "run_b_gated.json").read_text())

    rows = [
        ("Vision Calls", ra["vision_calls"], rb["vision_calls"], f"{ra['vision_calls']}", f"{rb['vision_calls']}", "-76.7%"),
        ("Total Energy (J)", pa["total_energy_joules"], pb["total_energy_joules"], f"{pa['total_energy_joules']:,.0f} J", f"{pb['total_energy_joules']:,.0f} J", "-67.9%"),
        ("Wall-Clock Time (s)", pa["elapsed_sec"], pb["elapsed_sec"], f"{pa['elapsed_sec']:,.0f} s", f"{pb['elapsed_sec']:,.0f} s", "-62.9%"),
        ("Min SoC Power (W)", pa["min_power_watts"], pb["min_power_watts"], f"{pa['min_power_watts']:.2f} W", f"{pb['min_power_watts']:.2f} W", "-77.1%"),
    ]

    W, H = 940, 420
    pl, pr, pt = 185, 138, 114
    bar_max_w = W - pl - pr
    row_h = 68

    out = _svg_open(W, H, "Experiment 01: Baseline vs Not-Attention A/B Reduction Summary")
    out.append('  <text x="36" y="34" font-size="18" font-weight="700" fill="#0f172a">Experiment 01: Baseline vs. Not-Attention Pre-Gate (Apple M1)</text>')
    out.append('  <text x="36" y="56" font-size="13" fill="#334155">Normalized to Baseline = 100% per metric • 100% Precision • 0.0 pp Event Recall Loss</text>')

    # Dedicated legend bar above bars
    out.append(f'  <rect x="36" y="68" width="{W - 72}" height="30" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append('  <rect x="52" y="76" width="14" height="14" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="1.2"/>')
    out.append('  <text x="74" y="87" font-size="12.5" font-weight="600" fill="#1e293b">Baseline (--gate off)</text>')
    out.append('  <rect x="240" y="76" width="14" height="14" rx="3" fill="#0284c7"/>')
    out.append('  <text x="262" y="87" font-size="12.5" font-weight="600" fill="#1e293b">Not-Attention (--gate on)</text>')

    for idx, (label, va, vb, la, lb, delta) in enumerate(rows):
        y0 = pt + idx * row_h
        wb = (vb / va) * bar_max_w if va else 0.0
        out.append(f'  <text x="{pl - 14}" y="{y0 + 30}" text-anchor="end" font-size="13.5" font-weight="600" fill="#0f172a">{escape(label)}</text>')
        out.append(f'  <rect x="{pl}" y="{y0 + 4}" width="{bar_max_w:.1f}" height="22" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-width="1.2"/>')
        out.append(f'  <text x="{pl + bar_max_w - 10:.1f}" y="{y0 + 19}" text-anchor="end" font-size="12" font-weight="700" fill="#991b1b">{escape(la)}</text>')
        out.append(f'  <rect x="{pl}" y="{y0 + 30}" width="{max(wb, 8):.1f}" height="22" rx="4" fill="#0284c7"/>')
        out.append(f'  <text x="{pl + max(wb, 8) + 10:.1f}" y="{y0 + 45}" font-size="12" font-weight="700" fill="#0369a1">{escape(lb)}</text>')
        px = W - pr + 22
        out.append(f'  <rect x="{px}" y="{y0 + 13}" width="88" height="30" rx="15" fill="#dcfce7" stroke="#16a34a" stroke-width="1.2"/>')
        out.append(f'  <text x="{px + 44}" y="{y0 + 33}" text-anchor="middle" font-size="13" font-weight="700" fill="#15803d">{escape(delta)}</text>')

    out.append(f'  <text x="36" y="{H - 16}" font-size="12" fill="#475569">Source: results/power_a.json, results/power_b.json, results/run_a_baseline.json, results/run_b_gated.json</text>')
    out.append("</svg>\n")
    out_path.write_text("\n".join(out))


def make_exp02_gut_salience(out_path: Path) -> None:
    data = json.loads((RESULTS_DIR / "exp02_gut_feeling_probe.json").read_text())
    frames = data["frames"]
    max_static_lo = data["separability"]["person_vs_static"]["log_odds"]["max_static"]
    thresh = -2.5

    W, H = 1040, 520
    pl, pr, pt, pb_m = 78, 36, 122, 82
    cw, ch = W - pl - pr, H - pt - pb_m
    y_min, y_max = -6.0, 4.4

    def sy(v: float) -> float:
        return pt + ch - ((v - y_min) / (y_max - y_min)) * ch

    colors = {
        "static": "#64748b",
        "person": "#0284c7",
        "package": "#d97706",
    }

    out = _svg_open(W, H, "Experiment 02: Token-0 Gut-Feeling Log-Odds Salience Across 16 Frames")
    out.append(f'  <text x="{pl}" y="34" font-size="18" font-weight="700" fill="#0f172a">Experiment 02: Token-0 Continuous Gut-Feeling Salience (log-odds ALERT / PASS)</text>')
    out.append(f'  <text x="{pl}" y="56" font-size="13" fill="#334155">Gemma 4 e2b Token-0 top_logprobs (~1.8 s/frame, before &lt;|channel&gt; CoT) — hidden salience beneath binary PASS</text>')

    # Dedicated legend band above plot
    out.append(f'  <rect x="{pl}" y="68" width="{cw}" height="32" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lx = pl + 14
    for cat, lbl in (("static", "Static (4)"), ("person", "Event 1: Person (7)"), ("package", "Event 2: Package (5)")):
        out.append(f'  <rect x="{lx}" y="77" width="14" height="14" rx="3" fill="{colors[cat]}"/>')
        out.append(f'  <text x="{lx + 20}" y="88" font-size="12.5" font-weight="600" fill="#1e293b">{lbl}</text>')
        lx += 170
    out.append(f'  <line x1="{lx}" y1="84" x2="{lx + 22}" y2="84" stroke="#16a34a" stroke-width="2" stroke-dasharray="6,3"/>')
    out.append(f'  <text x="{lx + 28}" y="88" font-size="12.5" font-weight="600" fill="#15803d">Threshold = -2.5 (0 FP • 2/2 events)</text>')

    # Gridlines
    for yv in (-6, -4, -2, 0, 2, 4):
        y = sy(yv)
        stroke = "#94a3b8" if yv == 0 else "#e2e8f0"
        sw = "1.2" if yv == 0 else "1"
        out.append(f'  <line x1="{pl}" y1="{y:.1f}" x2="{W - pr}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        out.append(f'  <text x="{pl - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#334155">{yv:+d}</text>')

    n = len(frames)
    step = cw / n
    bar_w = step * 0.62
    y_base = sy(y_min)

    for i, f in enumerate(frames):
        cx = pl + (i + 0.5) * step
        lo = f["log_odds"]
        y_top = sy(lo)
        fill = colors[f["category"]]
        out.append(f'  <rect x="{cx - bar_w / 2:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{max(y_base - y_top, 3):.1f}" rx="3" fill="{fill}" fill-opacity="0.9"/>')
        out.append(f'  <text x="{cx:.1f}" y="{y_top - 6:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">{lo:+.2f}</text>')
        out.append(f'  <text x="{cx:.1f}" y="{pt + ch + 20}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">f{f["frame"]:03d}</text>')
        out.append(f'  <text x="{cx:.1f}" y="{pt + ch + 36}" text-anchor="middle" font-size="11" fill="#475569">{f["gut_ratio"]:.1f}x</text>')

        if f["frame"] == 53:
            out.append(f'  <rect x="{cx - 64:.1f}" y="{y_top - 42:.1f}" width="128" height="22" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>')
            out.append(f'  <text x="{cx:.1f}" y="{y_top - 27:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0369a1">287.9× gut</text>')
        elif f["frame"] == 110:
            out.append(f'  <rect x="{cx - 64:.1f}" y="{y_top - 42:.1f}" width="128" height="22" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>')
            out.append(f'  <text x="{cx:.1f}" y="{y_top - 27:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">32.8× gut</text>')

    # Max static ceiling line (-4.11)
    y_ms = sy(max_static_lo)
    out.append(f'  <line x1="{pl}" y1="{y_ms:.1f}" x2="{W - pr}" y2="{y_ms:.1f}" stroke="#475569" stroke-width="1.4" stroke-dasharray="6,4"/>')
    out.append(f'  <rect x="{pl + 8}" y="{y_ms + 5:.1f}" width="218" height="20" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1"/>')
    out.append(f'  <text x="{pl + 117}" y="{y_ms + 19:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Max static ceiling: {max_static_lo:.2f} (f000)</text>')

    # Suggested threshold line (-2.5)
    y_th = sy(thresh)
    out.append(f'  <line x1="{pl}" y1="{y_th:.1f}" x2="{W - pr}" y2="{y_th:.1f}" stroke="#16a34a" stroke-width="2" stroke-dasharray="8,4"/>')
    out.append(f'  <rect x="{pl + 8}" y="{y_th - 24:.1f}" width="186" height="20" rx="4" fill="#dcfce7" stroke="#16a34a" stroke-width="1"/>')
    out.append(f'  <text x="{pl + 101}" y="{y_th - 10:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#15803d">Threshold: -2.50</text>')

    out.append(f'  <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ch}" stroke="#475569" stroke-width="1.3"/>')
    out.append(f'  <line x1="{pl}" y1="{pt + ch}" x2="{W - pr}" y2="{pt + ch}" stroke="#475569" stroke-width="1.3"/>')
    out.append(f'  <text x="{pl + cw / 2:.1f}" y="{H - 18}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Probed Frame Index (gut_ratio vs. static mean shown below)</text>')
    out.append(f'  <text x="22" y="{pt + ch / 2:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b" transform="rotate(-90 22 {pt + ch / 2:.1f})">Token-0 log-odds: ln(p(ALERT) / p(PASS))</text>')
    out.append("</svg>\n")
    out_path.write_text("\n".join(out))


def make_exp03_master_progression(out_path: Path) -> None:
    p1a = json.loads((RESULTS_DIR / "power_a.json").read_text())
    p1b = json.loads((RESULTS_DIR / "power_b.json").read_text())
    r1a = json.loads((RESULTS_DIR / "run_a_baseline.json").read_text())
    r1b = json.loads((RESULTS_DIR / "run_b_gated.json").read_text())

    p3a = json.loads((EXP03_DIR / "power_a.json").read_text())
    p3b = json.loads((EXP03_DIR / "power_b.json").read_text())
    r3a = json.loads((EXP03_DIR / "run_a_baseline.json").read_text())
    r3b = json.loads((EXP03_DIR / "run_b_gated.json").read_text())

    e0 = p1a["total_energy_joules"]
    configs = [
        {
            "name": "Exp 01 Baseline",
            "sub": "Polling (120) + CoT",
            "energy": p1a["total_energy_joules"],
            "energy_note": f"{p1a['total_energy_joules']:,.0f} J (1.0×)",
            "frame_recall": round(r1a["frame_recall"] * 100),
            "event_badge": "1/2 events",
            "event_ok": False,
            "color": "#dc2626",
            "bg": "#fee2e2",
        },
        {
            "name": "Exp 01 Gated",
            "sub": "PixelGate (28) + CoT",
            "energy": p1b["total_energy_joules"],
            "energy_note": f"{p1b['total_energy_joules']:,.0f} J (-67.9%)",
            "frame_recall": round(r1b["frame_recall"] * 100),
            "event_badge": "1/2 events",
            "event_ok": False,
            "color": "#ea580c",
            "bg": "#ffedd5",
        },
        {
            "name": "Exp 03 Baseline",
            "sub": "Polling (120) + Token-0 Gut",
            "energy": p3a["total_energy_joules"],
            "energy_note": f"{p3a['total_energy_joules']:,.0f} J (-85.6%)",
            "frame_recall": round(r3a["frame_recall"] * 100),
            "event_badge": "2/2 (100%)",
            "event_ok": True,
            "color": "#0284c7",
            "bg": "#e0f2fe",
        },
        {
            "name": "Exp 03 Not-Attention",
            "sub": "PixelGate (28) + Token-0 Gut",
            "energy": p3b["total_energy_joules"],
            "energy_note": f"{p3b['total_energy_joules']:,.0f} J (-94.7% • {e0 / p3b['total_energy_joules']:.1f}×)",
            "frame_recall": round(r3b["frame_recall"] * 100),
            "event_badge": "2/2 (100%)",
            "event_ok": True,
            "color": "#16a34a",
            "bg": "#dcfce7",
        },
    ]

    W, H = 1040, 440
    # Two clean side-by-side panels with shared row labels on left
    label_w = 215
    p1_x = label_w + 18
    p1_w = 360
    p2_x = p1_x + p1_w + 52
    p2_w = 270
    pt = 116
    row_h = 68

    out = _svg_open(W, H, "Not-Attention Master Progression: Energy vs Recall Across 4 Apple M1 Configs")
    out.append('  <text x="32" y="34" font-size="18.5" font-weight="700" fill="#0f172a">Not-Attention Master Progression: Apple M1 Energy vs. Recall (120 Frames)</text>')
    out.append('  <text x="32" y="56" font-size="13" fill="#334155">Two-axis inhibition: Sensory (PixelDiffGate) + Cognitive (Token-0 Gut Log-Odds) = 18.9× less energy, 100% event recall, 0 FP</text>')

    # Panel headers
    out.append(f'  <rect x="{p1_x}" y="72" width="{p1_w}" height="28" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'  <text x="{p1_x + p1_w / 2:.1f}" y="90" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">Total M1 SoC Energy (Joules — lower is better)</text>')

    out.append(f'  <rect x="{p2_x}" y="72" width="{W - p2_x - 28}" height="28" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'  <text x="{p2_x + (W - p2_x - 28) / 2:.1f}" y="90" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">Frame Recall % &amp; Event Recall (0 FP across all 4)</text>')

    max_e = 7000.0
    for idx, c in enumerate(configs):
        y0 = pt + idx * row_h
        # Highlight row 4 subtly
        if idx == 3:
            out.append(f'  <rect x="20" y="{y0 - 4}" width="{W - 40}" height="{row_h - 6}" rx="8" fill="#f0fdf4" stroke="#86efac" stroke-width="1.2"/>')

        # Shared row label
        out.append(f'  <text x="{label_w}" y="{y0 + 23}" text-anchor="end" font-size="13.5" font-weight="700" fill="#0f172a">{escape(c["name"])}</text>')
        out.append(f'  <text x="{label_w}" y="{y0 + 41}" text-anchor="end" font-size="12" fill="#475569">{escape(c["sub"])}</text>')

        # Left panel: Energy bar
        ew = max((c["energy"] / max_e) * p1_w, 10.0)
        out.append(f'  <rect x="{p1_x}" y="{y0 + 14}" width="{p1_w}" height="28" rx="5" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p1_x}" y="{y0 + 14}" width="{ew:.1f}" height="28" rx="5" fill="{c["color"]}"/>')
        if ew > 180:
            out.append(f'  <text x="{p1_x + ew - 10:.1f}" y="{y0 + 32}" text-anchor="end" font-size="12.5" font-weight="700" fill="#ffffff">{escape(c["energy_note"])}</text>')
        else:
            out.append(f'  <text x="{p1_x + ew + 10:.1f}" y="{y0 + 32}" font-size="12.5" font-weight="700" fill="#0f172a">{escape(c["energy_note"])}</text>')

        # Right panel: Frame Recall % bar + Event Recall pill
        rw = (c["frame_recall"] / 100.0) * p2_w
        out.append(f'  <rect x="{p2_x}" y="{y0 + 14}" width="{p2_w}" height="28" rx="5" fill="#f1f5f9"/>')
        out.append(f'  <rect x="{p2_x}" y="{y0 + 14}" width="{rw:.1f}" height="28" rx="5" fill="{c["color"]}"/>')
        if rw > 62:
            out.append(f'  <text x="{p2_x + rw - 10:.1f}" y="{y0 + 32}" text-anchor="end" font-size="12.5" font-weight="700" fill="#ffffff">{c["frame_recall"]}%</text>')
        else:
            out.append(f'  <text x="{p2_x + rw + 8:.1f}" y="{y0 + 32}" font-size="12.5" font-weight="700" fill="#0f172a">{c["frame_recall"]}%</text>')

        # Event Recall pill
        bx = p2_x + p2_w + 14
        pill_fill = "#dcfce7" if c["event_ok"] else "#fee2e2"
        pill_stroke = "#16a34a" if c["event_ok"] else "#dc2626"
        pill_text = "#15803d" if c["event_ok"] else "#991b1b"
        out.append(f'  <rect x="{bx}" y="{y0 + 14}" width="96" height="28" rx="14" fill="{pill_fill}" stroke="{pill_stroke}" stroke-width="1.2"/>')
        out.append(f'  <text x="{bx + 48}" y="{y0 + 32}" text-anchor="middle" font-size="12" font-weight="700" fill="{pill_text}">{escape(c["event_badge"])}</text>')

    out.append(f'  <text x="32" y="{H - 18}" font-size="12" fill="#475569">All 4 runs measured on Apple M1 (Ollama gemma4:e2b + powermetrics) • Precision = 100% (0 false alerts) in every configuration</text>')
    out.append("</svg>\n")
    out_path.write_text("\n".join(out))


def main() -> int:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    targets = [
        (CHARTS_DIR / "exp01_power_timeline.svg", make_exp01_power_timeline),
        (CHARTS_DIR / "exp01_ab_comparison.svg", make_exp01_ab_comparison),
        (CHARTS_DIR / "exp02_gut_salience.svg", make_exp02_gut_salience),
        (CHARTS_DIR / "exp03_master_progression.svg", make_exp03_master_progression),
        (CHARTS_DIR / "exp03_power_timeline.svg", make_exp03_power_timeline),
    ]
    for path, fn in targets:
        fn(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
