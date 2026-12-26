#!/usr/bin/env python3
"""Merge Run A / Run B vision loop JSONs and power JSONs into a PR summary Markdown table.

Usage:
    python3 scripts/make_pr_table.py \
        --run-a results/run_a_baseline.json \
        --run-b results/run_b_gated.json \
        --power-a results/power_a.json \
        --power-b results/power_b.json \
        --out results/pr_summary_table.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional, Tuple


def _load_json(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, "r") as fh:
        return json.load(fh)


def _extract_recall(run: Dict[str, Any]) -> Tuple[Optional[float], Optional[int], Optional[int], Optional[float]]:
    """Return (event_recall, events_caught, events_total, frame_recall)."""
    rec = run.get("recall")
    if isinstance(rec, dict):
        return (
            rec.get("event_recall"),
            rec.get("events_caught"),
            rec.get("events_total"),
            rec.get("frame_recall"),
        )
    return (
        run.get("event_recall"),
        run.get("events_caught"),
        run.get("events_total"),
        run.get("frame_recall"),
    )


def _fmt_pct_delta(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "N/A"
    diff = b - a
    if a == 0:
        if b == 0:
            return "0.0%"
        return f"{diff:+.2f}"
    pct = (diff / a) * 100.0
    return f"{pct:+.1f}%"


def _fmt_num(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_recall(run: Dict[str, Any]) -> str:
    ev_rec, caught, total, fr_rec = _extract_recall(run)
    if ev_rec is None:
        if total == 0:
            return f"0/0 GT events in slice ({run.get('events_detected', 0)} alerts)"
        return f"{run.get('events_detected', 'N/A')} alerts (no GT)"
    base = f"{ev_rec * 100:.0f}%"
    if caught is not None and total is not None:
        base = f"{caught}/{total} ({base})"
    if fr_rec is not None:
        base += f" [frame {fr_rec * 100:.0f}%]"
    return base


def _fmt_recall_delta(run_a: Dict[str, Any], run_b: Dict[str, Any]) -> str:
    a_ev = _extract_recall(run_a)[0]
    b_ev = _extract_recall(run_b)[0]
    if a_ev is None or b_ev is None:
        return "N/A"
    pp = (b_ev - a_ev) * 100.0
    if abs(pp) < 1e-9:
        return "0.0 pp (no loss)"
    return f"{pp:+.1f} pp"


def build_table(
    run_a: Dict[str, Any],
    run_b: Dict[str, Any],
    power_a: Dict[str, Any],
    power_b: Dict[str, Any],
) -> str:
    """Render the PR comparison Markdown table from parsed JSON dicts."""
    n_frames = run_a.get("total_frames") or run_b.get("total_frames") or 120
    fps = (run_a.get("config") or {}).get("fps")
    if fps is None:
        fps = (run_b.get("config") or {}).get("fps")
    if fps is None:
        fps = 1.0
    if fps and fps > 0:
        header_scope = f"{n_frames / fps:.0f}s, {n_frames}-frame {fps:g}-fps loop"
    else:
        header_scope = f"{n_frames}-frame unpaced loop"

    calls_a = run_a.get("vision_calls")
    calls_b = run_b.get("vision_calls")

    measured_a = bool(power_a.get("power_measured")) and (power_a.get("sample_count", 0) > 0)
    measured_b = bool(power_b.get("power_measured")) and (power_b.get("sample_count", 0) > 0)

    avg_w_a = power_a.get("avg_power_watts") if measured_a else None
    avg_w_b = power_b.get("avg_power_watts") if measured_b else None
    peak_w_a = power_a.get("peak_power_watts") if measured_a else None
    peak_w_b = power_b.get("peak_power_watts") if measured_b else None
    joules_a = power_a.get("total_energy_joules") if measured_a else None
    joules_b = power_b.get("total_energy_joules") if measured_b else None
    trap_j_a = power_a.get("trapezoid_energy_joules") if measured_a else None
    trap_j_b = power_b.get("trapezoid_energy_joules") if measured_b else None

    elapsed_a = power_a.get("elapsed_sec") if power_a else run_a.get("elapsed_sec")
    elapsed_b = power_b.get("elapsed_sec") if power_b else run_b.get("elapsed_sec")

    lines = [
        f"| Metric ({header_scope}) | Baseline (`--gate off`) | Not-Attention (`--gate on`) | Delta |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Gemma 4 Vision Calls** | {calls_a if calls_a is not None else 'N/A'} | {calls_b if calls_b is not None else 'N/A'} | {_fmt_pct_delta(calls_a, calls_b)} |",
        f"| **Avg SoC Power (Watts)** | {_fmt_num(avg_w_a, 2, ' W')} | {_fmt_num(avg_w_b, 2, ' W')} | {_fmt_pct_delta(avg_w_a, avg_w_b)} |",
        f"| **Peak SoC Power (Watts)** | {_fmt_num(peak_w_a, 2, ' W')} | {_fmt_num(peak_w_b, 2, ' W')} | {_fmt_pct_delta(peak_w_a, peak_w_b)} |",
        f"| **Total Energy (Joules)** | {_fmt_num(joules_a, 1, ' J')} | {_fmt_num(joules_b, 1, ' J')} | {_fmt_pct_delta(joules_a, joules_b)} |",
        f"| **Trapezoid Energy (Joules)** | {_fmt_num(trap_j_a, 1, ' J')} | {_fmt_num(trap_j_b, 1, ' J')} | {_fmt_pct_delta(trap_j_a, trap_j_b)} |",
        f"| **Real Events Caught (Recall)** | {_fmt_recall(run_a)} | {_fmt_recall(run_b)} | {_fmt_recall_delta(run_a, run_b)} |",
        f"| **Wall-Clock Elapsed (sec)** | {_fmt_num(elapsed_a, 1, ' s')} | {_fmt_num(elapsed_b, 1, ' s')} | {_fmt_pct_delta(elapsed_a, elapsed_b)} |",
    ]

    notes = []
    power_enabled_a = bool(power_a.get("power_measured"))
    power_enabled_b = bool(power_b.get("power_measured"))
    if not (power_enabled_a and power_enabled_b):
        notes.append("Power telemetry was skipped (`--no-power` / dry mode); run with `sudo ./run_ab_benchmark.sh` for M1 Watts & Joules.")
    elif not (measured_a and measured_b):
        notes.append("WARNING: `powermetrics` ran but captured 0 power samples (check raw `*.powermetrics.txt` logs).")
    if (run_a.get("config") or {}).get("mock_vision") or (run_b.get("config") or {}).get("mock_vision"):
        notes.append("Vision inference used `--mock-vision` (dry run); unset `MOCK` to benchmark real Ollama `gemma4:e2b`.")
    gate_ms = run_b.get("avg_gate_ms")
    if gate_ms is not None and run_b:
        notes.append(f"Pre-gate average latency: {gate_ms:.3f} ms/frame (skipped {run_b.get('frames_skipped', 0)}/{n_frames} frames).")
    overruns_a = run_a.get("tick_overruns") or 0
    overruns_b = run_b.get("tick_overruns") or 0
    if overruns_a or overruns_b:
        notes.append(f"Tick overruns (>1/fps): baseline={overruns_a}, gated={overruns_b}.")
    if notes:
        lines.append("")
        for n in notes:
            lines.append(f"> {n}")

    return "\n".join(lines) + "\n"


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-a", default="results/run_a_baseline.json")
    ap.add_argument("--run-b", default="results/run_b_gated.json")
    ap.add_argument("--power-a", default="results/power_a.json")
    ap.add_argument("--power-b", default="results/power_b.json")
    ap.add_argument("--out", default="results/pr_summary_table.md")
    args = ap.parse_args(argv)

    table = build_table(
        _load_json(args.run_a),
        _load_json(args.run_b),
        _load_json(args.power_a),
        _load_json(args.power_b),
    )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(table)

    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
