#!/usr/bin/env python3
"""Experiment 05: Un-leaked held-out evaluation of StatelessGate vs. Stage0NotAttentionGate.

Strictly separates `split == "calibration"` (threshold fitting ONLY) from
`split == "test"` (held-out evaluation ONLY). Supports single-arm execution
(`--only stateless|stage0`) for separate Apple M1 `bench_power.py` measurements
and `--merge-*` mode for combined JSON + PR Markdown summary generation.

Usage:
    python3 -m benchmarks.text.run_exp05_unleaked --mock --limit-test-streams 5
    python3 src/eval/run_exp05_unleaked.py --calibrate-only --out results/exp05/calibration.json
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
    cal = [s for s in streams if s.get("split") == "calibration"]
    test = [s for s in streams if s.get("split") == "test"]
    return {"calibration": cal, "test": test}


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


def _check_live_backends(client: Any, embedder: Any, args: argparse.Namespace) -> int:
    if not client.ping():
        print(
            f"ERROR: Ollama not reachable at {args.host} "
            f"(run `ollama serve`, `ollama pull {args.model}`, and `ollama pull {args.embed_model}`)",
            file=sys.stderr,
        )
        return 2
    if not client.has_model():
        print(
            f"ERROR: LLM model `{args.model}` not found in Ollama (run `ollama pull {args.model}`)",
            file=sys.stderr,
        )
        return 3
    if not embedder.has_model():
        print(
            f"ERROR: Embedding model `{args.embed_model}` not found in Ollama "
            f"(run `ollama pull {args.embed_model}`)",
            file=sys.stderr,
        )
        return 3
    return 0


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
        if verbose and ((idx + 1) % 5 == 0 or idx + 1 == len(test_streams)):
            print(f"[exp05:stateless] {idx + 1}/{len(test_streams)} test streams", file=sys.stderr, flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    m = aggregate_metrics(records)
    chunks = m["chunks_evaluated"]
    m.update(
        {
            "llm_calls": chunks,
            "stage0_skips": 0,
            "llm_calls_skipped_pct": 0.0,
            "unseen_paraphrase_recall_pct": m["subtle_violation_recall_paraphrased_pct"],
            "avg_embed_ms": 0.0,
            "elapsed_sec": elapsed,
        }
    )
    return m


def evaluate_stage0_arm(
    test_streams: List[Dict[str, Any]],
    client: Any,
    embedder: Any,
    tau_novelty: float,
    tau_embed: float,
    pulse_k: int = 32,
    warmup_chunks: int = 5,
    max_prototypes: int = 16,
    verify_collisions: bool = True,
    predict_violations: bool = False,
    violation_examples_per_rule: int = 3,
    verbose: bool = True,
) -> Dict[str, Any]:
    from nonattention.memory.active_forgetting import ActiveForgettingBuffer
    from nonattention.memory.embedding_constraints import EmbeddingConstraintTable, RoutinePrototypeBank
    from nonattention.routers.stage0_gate import Stage0NotAttentionGate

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
        predict_violations=predict_violations,
        violation_examples_per_rule=violation_examples_per_rule,
    )

    records: List[Dict[str, Any]] = []
    total_llm_calls = 0
    total_stage0_skips = 0
    embed_latencies: List[float] = []

    t0 = time.perf_counter()
    for idx, stream in enumerate(test_streams):
        gate.reset()
        results = []
        for chunk in stream.get("chunks", []):
            res = gate.process_chunk(chunk)
            results.append(res)
            embed_latencies.append(float(getattr(res, "embed_ms", 0.0) or 0.0))
        st = gate.stats()
        total_llm_calls += int(st.get("llm_calls", 0))
        total_stage0_skips += int(st.get("stage0_skips", 0))
        records.append({"stream": stream, "results": results, "forgetting_stats": st})
        if verbose and ((idx + 1) % 5 == 0 or idx + 1 == len(test_streams)):
            print(
                f"[exp05:stage0] {idx + 1}/{len(test_streams)} test streams "
                f"(skips={total_stage0_skips}, llm_calls={total_llm_calls})",
                file=sys.stderr,
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 3)
    m = aggregate_metrics(records)
    chunks = m["chunks_evaluated"]
    skips_pct = round((100.0 * total_stage0_skips / chunks), 2) if chunks > 0 else 0.0
    avg_embed = round((sum(embed_latencies) / len(embed_latencies)), 3) if embed_latencies else 0.0
    m.update(
        {
            "llm_calls": total_llm_calls,
            "stage0_skips": total_stage0_skips,
            "llm_calls_skipped_pct": skips_pct,
            "unseen_paraphrase_recall_pct": m["subtle_violation_recall_paraphrased_pct"],
            "avg_embed_ms": avg_embed,
            "elapsed_sec": elapsed,
        }
    )
    return m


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


def format_exp05_markdown(
    stateless: Dict[str, Any],
    stage0: Dict[str, Any],
    power_stateless: Optional[Dict[str, Any]] = None,
    power_stage0: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    meta = meta or {}
    n_streams = stage0.get("streams_evaluated") or stateless.get("streams_evaluated") or 0
    n_chunks = stage0.get("chunks_evaluated") or stateless.get("chunks_evaluated") or 0
    embed_model = meta.get("embed_model", "all-minilm")
    mode = meta.get("mode", "gut-logodds")

    def _m(d: Dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k)
        return float(v) if v is not None else None

    def _f(v: Optional[float], unit: str = "%", dec: int = 1) -> str:
        return "N/A" if v is None else f"{v:.{dec}f}{unit}"

    rows = [
        ("**LLM Calls (Gemma 4 E2B)**", f"{int(stateless.get('llm_calls', 0))}", f"{int(stage0.get('llm_calls', 0))}", _fmt_pct_delta(_m(stateless, "llm_calls"), _m(stage0, "llm_calls"))),
        ("**Stage-0 Skips (% Chunks)**", _f(_m(stateless, "llm_calls_skipped_pct")), _f(_m(stage0, "llm_calls_skipped_pct")), _fmt_pp(_m(stateless, "llm_calls_skipped_pct"), _m(stage0, "llm_calls_skipped_pct"))),
        ("**Noise Drop Rate (%)**", _f(_m(stateless, "noise_drop_rate_pct")), _f(_m(stage0, "noise_drop_rate_pct")), _fmt_pp(_m(stateless, "noise_drop_rate_pct"), _m(stage0, "noise_drop_rate_pct"))),
        ("**Standard Anomaly Recall (%)**", _f(_m(stateless, "standard_anomaly_recall_pct")), _f(_m(stage0, "standard_anomaly_recall_pct")), _fmt_pp(_m(stateless, "standard_anomaly_recall_pct"), _m(stage0, "standard_anomaly_recall_pct"))),
        ("**Unseen Paraphrase Recall (%)**", _f(_m(stateless, "unseen_paraphrase_recall_pct")), _f(_m(stage0, "unseen_paraphrase_recall_pct")), _fmt_pp(_m(stateless, "unseen_paraphrase_recall_pct"), _m(stage0, "unseen_paraphrase_recall_pct"))),
        ("**Precision (%)**", _f(_m(stateless, "precision_pct")), _f(_m(stage0, "precision_pct")), _fmt_pp(_m(stateless, "precision_pct"), _m(stage0, "precision_pct"))),
        ("**Context Bytes Dropped (%)**", _f(_m(stateless, "context_bytes_dropped_pct")), _f(_m(stage0, "context_bytes_dropped_pct")), _fmt_pp(_m(stateless, "context_bytes_dropped_pct"), _m(stage0, "context_bytes_dropped_pct"))),
        ("**Avg Latency (ms/chunk)**", _f(_m(stateless, "avg_latency_ms_per_chunk"), " ms", 2), _f(_m(stage0, "avg_latency_ms_per_chunk"), " ms", 2), _fmt_pct_delta(_m(stateless, "avg_latency_ms_per_chunk"), _m(stage0, "avg_latency_ms_per_chunk"))),
        ("**Avg Embed Latency (ms/chunk)**", _f(_m(stateless, "avg_embed_ms"), " ms", 2), _f(_m(stage0, "avg_embed_ms"), " ms", 2), "—"),
        ("**Peak RSS RAM (MB)**", _f(_m(stateless, "peak_rss_mb"), " MB", 1), _f(_m(stage0, "peak_rss_mb"), " MB", 1), _fmt_pct_delta(_m(stateless, "peak_rss_mb"), _m(stage0, "peak_rss_mb"))),
    ]

    pa = power_stateless or {}
    pb = power_stage0 or {}
    has_power = bool(pa or pb)
    measured_a = bool(pa.get("power_measured")) and (pa.get("sample_count", 0) > 0)
    measured_b = bool(pb.get("power_measured")) and (pb.get("sample_count", 0) > 0)
    if has_power:
        avg_wa = pa.get("avg_power_watts") if measured_a else None
        avg_wb = pb.get("avg_power_watts") if measured_b else None
        ja = pa.get("total_energy_joules") if measured_a else None
        jb = pb.get("total_energy_joules") if measured_b else None
        ela = pa.get("elapsed_sec")
        elb = pb.get("elapsed_sec")
        rows.extend([
            ("**Avg SoC Power (Watts)**", _f(avg_wa, " W", 2), _f(avg_wb, " W", 2), _fmt_pct_delta(avg_wa, avg_wb)),
            ("**Total Energy (Joules)**", _f(ja, " J", 1), _f(jb, " J", 1), _fmt_pct_delta(ja, jb)),
            ("**Wall-Clock Elapsed (s)**", _f(ela, " s", 1), _f(elb, " s", 1), _fmt_pct_delta(ela, elb)),
        ])

    pred_tag = " • +TRIZ#10 pred-viol" if meta.get("predict_violations") else ""
    lines = [
        f"| Metric (Exp 05 Held-Out Test: {n_streams} streams / {n_chunks} chunks • `{mode}` • `{embed_model}`{pred_tag}) | Stateless Gate | Stage-0 Not-Attention | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, a_s, b_s, d_s in rows:
        lines.append(f"| {name} | {a_s} | {b_s} | {d_s} |")

    notes: List[str] = []
    tau_n = meta.get("tau_novelty")
    tau_e = meta.get("tau_embed")
    if tau_n is not None and tau_e is not None:
        pv_note = (
            f"; +TRIZ#10 pred-viol ({meta.get('violation_examples_per_rule', 3)} examples/rule)"
            if meta.get("predict_violations")
            else ""
        )
        notes.append(f"Held-out thresholds fitted strictly on calibration split: `tau_novelty={tau_n:.4f}`, `tau_embed={tau_e:.4f}` (zero domain lexicon{pv_note}).")
    if meta.get("mock"):
        notes.append("Ran in `--mock` offline mode; unset `--mock` / `MOCK=0` for live Ollama `gemma4:e2b` + `all-minilm`.")
    if has_power and not (bool(pa.get("power_measured")) and bool(pb.get("power_measured"))):
        notes.append("Power telemetry skipped (`--no-power`); run `sudo PYTHON=$(which python3) ./run_exp05_benchmark.sh` for real M1 Watts & Joules.")
    elif has_power and not (measured_a and measured_b):
        notes.append("WARNING: `powermetrics` ran but captured 0 power samples.")
    if notes:
        lines.append("")
        for n in notes:
            lines.append(f"> {n}")
    return "\n".join(lines) + "\n"


def _load_json_optional(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text())


def _extract_arm(payload: Dict[str, Any], arm: str) -> Dict[str, Any]:
    if arm in payload and isinstance(payload[arm], dict):
        return payload[arm]
    if "metrics" in payload and isinstance(payload["metrics"], dict):
        return payload["metrics"]
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment 05: Un-leaked Stage-0 Not-Attention benchmark")
    ap.add_argument("--dataset", default="data/unseen_trap.jsonl")
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--embed-model", default="all-minilm")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--mode", choices=["gut-logodds", "binary"], default="gut-logodds")
    ap.add_argument("--log-odds-threshold", type=float, default=-2.0)
    ap.add_argument("--pulse-k", type=int, default=32)
    ap.add_argument("--warmup-chunks", type=int, default=5)
    ap.add_argument("--max-prototypes", type=int, default=16)
    ap.add_argument("--tau-novelty", type=float, default=None)
    ap.add_argument("--tau-embed", type=float, default=None)
    ap.add_argument("--calibration-json", default=None, help="Load pre-calibrated thresholds JSON")
    ap.add_argument("--calibrate-only", action="store_true", help="Fit thresholds ONLY on calibration split and exit")
    ap.add_argument("--limit-test-streams", type=int, default=None)
    ap.add_argument("--only", choices=["stateless", "stage0", "both"], default="both")
    ver_group = ap.add_mutually_exclusive_group()
    ver_group.add_argument("--verify-collisions", dest="verify_collisions", action="store_true", default=True)
    ver_group.add_argument("--no-verify-collisions", dest="verify_collisions", action="store_false")
    ap.add_argument("--predict-violations", action="store_true", default=False,
                    help="TRIZ #10: synthesize violation examples per policy rule at index time")
    ap.add_argument("--violation-examples", type=int, default=3,
                    help="Number of synthetic violation examples per policy rule when --predict-violations is set")
    ap.add_argument("--merge-stateless", default=None)
    ap.add_argument("--merge-stage0", default=None)
    ap.add_argument("--power-stateless", default=None)
    ap.add_argument("--power-stage0", default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--warmup-only", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default="results/exp05/exp05_report.json")
    ap.add_argument("--table-out", default="results/exp05/pr_summary_table.md")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    # Merge-only mode
    if args.merge_stateless or args.merge_stage0:
        if not (args.merge_stateless and args.merge_stage0):
            ap.error("Both --merge-stateless and --merge-stage0 are required when merging")
        a_raw = json.loads(Path(args.merge_stateless).read_text())
        b_raw = json.loads(Path(args.merge_stage0).read_text())
        stateless_m = _extract_arm(a_raw, "stateless")
        stage0_m = _extract_arm(b_raw, "stage0")
        pa = _load_json_optional(args.power_stateless)
        pb = _load_json_optional(args.power_stage0)
        cal = _load_json_optional(args.calibration_json)
        merged_cfg = dict(b_raw.get("config") or a_raw.get("config") or {})
        if cal:
            merged_cfg.setdefault("tau_novelty", cal.get("tau_novelty"))
            merged_cfg.setdefault("tau_embed", cal.get("tau_embed"))
            if "predict_violations" in cal:
                merged_cfg.setdefault("predict_violations", cal.get("predict_violations"))
        report = {
            "config": merged_cfg,
            "calibration": cal,
            "stateless": stateless_m,
            "stage0": stage0_m,
            "power_stateless": pa,
            "power_stage0": pb,
        }
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        table = format_exp05_markdown(stateless_m, stage0_m, pa, pb, meta=merged_cfg)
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

    try:
        if not args.mock:
            rc = _check_live_backends(client, embedder, args)
            if rc != 0:
                return rc

        if args.warmup_only:
            if not args.mock:
                ms_llm = float(client.warmup())
                ms_emb = float(embedder.warmup())
                print(
                    f"[exp05] warmup complete: {args.model}={ms_llm:.1f}ms, "
                    f"{args.embed_model}={ms_emb:.1f}ms",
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
                print(f"ERROR: No `split == 'calibration'` streams found in {args.dataset}", file=sys.stderr)
                return 2
            cal_res = calibrate_stage0_thresholds(
                cal_streams,
                embedder=embedder,
                warmup_chunks=args.warmup_chunks,
                max_prototypes=args.max_prototypes,
                client=client,
                predict_violations=args.predict_violations,
                violation_examples_per_rule=args.violation_examples,
            )
            cal_payload = {
                "dataset": args.dataset,
                "embed_model": args.embed_model,
                "predict_violations": args.predict_violations,
                "violation_examples_per_rule": args.violation_examples,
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
            print(f"ERROR: No `split == 'test'` streams found in {args.dataset}", file=sys.stderr)
            return 2

        if not args.mock and not args.no_warmup:
            client.warmup()
            embedder.warmup()

        cal_data = _load_json_optional(args.calibration_json)
        tau_novelty = args.tau_novelty
        tau_embed = args.tau_embed
        if cal_data:
            if tau_novelty is None:
                tau_novelty = cal_data.get("tau_novelty")
            if tau_embed is None:
                tau_embed = cal_data.get("tau_embed")

        # If running stage0 without explicit thresholds or --calibration-json, calibrate strictly on cal split
        if args.only in ("stage0", "both") and (tau_novelty is None or tau_embed is None):
            if cal_streams:
                cal_data = calibrate_stage0_thresholds(
                    cal_streams,
                    embedder=embedder,
                    warmup_chunks=args.warmup_chunks,
                    max_prototypes=args.max_prototypes,
                    client=client,
                    predict_violations=args.predict_violations,
                    violation_examples_per_rule=args.violation_examples,
                )
                if tau_novelty is None:
                    tau_novelty = float(cal_data["tau_novelty"])
                if tau_embed is None:
                    tau_embed = float(cal_data["tau_embed"])
            else:
                tau_novelty = 0.22 if tau_novelty is None else tau_novelty
                tau_embed = 0.45 if tau_embed is None else tau_embed

        run_cfg: Dict[str, Any] = {
            "dataset": args.dataset,
            "model": args.model,
            "embed_model": args.embed_model,
            "host": args.host,
            "mode": args.mode,
            "log_odds_threshold": args.log_odds_threshold,
            "pulse_k": args.pulse_k,
            "warmup_chunks": args.warmup_chunks,
            "max_prototypes": args.max_prototypes,
            "tau_novelty": tau_novelty,
            "tau_embed": tau_embed,
            "verify_collisions": args.verify_collisions,
            "predict_violations": args.predict_violations,
            "violation_examples_per_rule": args.violation_examples,
            "test_streams_count": len(test_streams),
            "mock": args.mock,
        }

        if args.only == "stateless":
            m = evaluate_stateless_arm(test_streams, client, verbose=not args.quiet)
            payload = {"config": run_cfg, "arm": "stateless", "stateless": m, "metrics": m}
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n")
            print(json.dumps(m, indent=2))
            return 0

        if args.only == "stage0":
            m = evaluate_stage0_arm(
                test_streams,
                client=client,
                embedder=embedder,
                tau_novelty=float(tau_novelty),
                tau_embed=float(tau_embed),
                pulse_k=args.pulse_k,
                warmup_chunks=args.warmup_chunks,
                max_prototypes=args.max_prototypes,
                verify_collisions=args.verify_collisions,
                predict_violations=args.predict_violations,
                violation_examples_per_rule=args.violation_examples,
                verbose=not args.quiet,
            )
            payload = {"config": run_cfg, "arm": "stage0", "stage0": m, "metrics": m}
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n")
            print(json.dumps(m, indent=2))
            return 0

        # Both arms on strictly held-out test streams
        stateless_m = evaluate_stateless_arm(test_streams, client, verbose=not args.quiet)
        stage0_m = evaluate_stage0_arm(
            test_streams,
            client=client,
            embedder=embedder,
            tau_novelty=float(tau_novelty),
            tau_embed=float(tau_embed),
            pulse_k=args.pulse_k,
            warmup_chunks=args.warmup_chunks,
            max_prototypes=args.max_prototypes,
            verify_collisions=args.verify_collisions,
            predict_violations=args.predict_violations,
            violation_examples_per_rule=args.violation_examples,
            verbose=not args.quiet,
        )
    except (ModelNotFoundError, EmbedModelNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    finally:
        if hasattr(client, "close"):
            client.close()
        if hasattr(embedder, "close"):
            embedder.close()

    report = {
        "config": run_cfg,
        "calibration": cal_data,
        "stateless": stateless_m,
        "stage0": stage0_m,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    table = format_exp05_markdown(stateless_m, stage0_m, meta=run_cfg)
    if args.table_out:
        tp = Path(args.table_out)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(table)
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
