#!/usr/bin/env python3
"""Week 2 head-to-head comparison: StatelessGate vs. NotAttentionGate.

Supports running both arms back-to-back, running a single arm (`--only`) for
separate `bench_power.py` measurements, or merging saved arm + power JSONs.

Usage:
    python3 -m benchmarks.text.run_week2_compare --mock --limit-streams 20
    python3 src/eval/run_week2_compare.py --hash-backend semantic --mock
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

from benchmarks.text.metrics import (  # noqa: E402
    aggregate_metrics,
    format_comparison_markdown,
    load_config,
    load_streams,
)


def _build_client(args: argparse.Namespace, cfg: Dict[str, Any]):
    from nonattention.clients.gemma_gate import GemmaGateClient, MockGemmaGateClient

    if args.mock:
        return MockGemmaGateClient()
    return GemmaGateClient(
        model=args.model or cfg["model"],
        host=args.host or cfg["host"],
        timeout=args.timeout,
        mode=args.mode or cfg["mode"],
        log_odds_threshold=(
            args.log_odds_threshold
            if args.log_odds_threshold is not None
            else cfg["log_odds_threshold"]
        ),
    )


def evaluate_stateless(
    streams: List[Dict[str, Any]],
    client: Any,
    verbose: bool = True,
) -> Dict[str, Any]:
    from nonattention.routers.stateless_gate import StatelessGate

    gate = StatelessGate(client)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for s_idx, stream in enumerate(streams):
        gate.reset()
        results = [gate.process_chunk(c) for c in stream.get("chunks", [])]
        records.append({"stream": stream, "results": results, "forgetting_stats": None})
        if verbose and ((s_idx + 1) % 25 == 0 or s_idx + 1 == len(streams)):
            print(f"[week2:stateless] {s_idx + 1}/{len(streams)} streams", file=sys.stderr, flush=True)
    metrics = aggregate_metrics(records)
    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return metrics


def evaluate_not_attention(
    streams: List[Dict[str, Any]],
    client: Any,
    hash_backend: str = "lsh",
    tau_lsh: float = 0.30,
    pulse_k: int = 32,
    verify_collisions: bool = True,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    from nonattention.memory.active_forgetting import ActiveForgettingBuffer
    from nonattention.memory.lsh_constraints import make_constraint_table
    from nonattention.routers.not_attention_gate import NotAttentionGate

    memory = make_constraint_table(backend=hash_backend, threshold=tau_lsh, seed=seed)
    forgetting = ActiveForgettingBuffer()
    gate = NotAttentionGate(
        client=client,
        memory=memory,
        forgetting=forgetting,
        tau_lsh=tau_lsh,
        pulse_k=pulse_k,
        verify_collisions=verify_collisions,
    )

    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for s_idx, stream in enumerate(streams):
        gate.reset()
        results = [gate.process_chunk(c) for c in stream.get("chunks", [])]
        records.append(
            {
                "stream": stream,
                "results": results,
                "forgetting_stats": gate.forgetting_stats(),
            }
        )
        if verbose and ((s_idx + 1) % 25 == 0 or s_idx + 1 == len(streams)):
            print(f"[week2:not_attention] {s_idx + 1}/{len(streams)} streams", file=sys.stderr, flush=True)
    metrics = aggregate_metrics(records)
    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return metrics


def _load_json_optional(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _extract_arm_metrics(payload: Dict[str, Any], arm: str) -> Dict[str, Any]:
    if arm in payload and isinstance(payload[arm], dict):
        return payload[arm]
    if "metrics" in payload and isinstance(payload["metrics"], dict):
        return payload["metrics"]
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Week 2 head-to-head Stateless vs Not-Attention benchmark")
    ap.add_argument("--dataset", default="data/contradiction_trap.jsonl")
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--hash-backend", choices=["lsh", "semantic"], default="lsh")
    ver_group = ap.add_mutually_exclusive_group()
    ver_group.add_argument("--verify-collisions", dest="verify_collisions", action="store_true", default=True)
    ver_group.add_argument("--no-verify-collisions", dest="verify_collisions", action="store_false")
    ap.add_argument("--limit-streams", type=int, default=None)
    ap.add_argument("--mode", choices=["gut-logodds", "binary"], default=None)
    ap.add_argument("--log-odds-threshold", type=float, default=None)
    ap.add_argument("--tau-lsh", type=float, default=None)
    ap.add_argument("--pulse-k", type=int, default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--warmup-only", action="store_true")
    ap.add_argument("--only", choices=["stateless", "not_attention"], default=None,
                    help="Run only one arm (for separate bench_power.py measurements)")
    ap.add_argument("--merge-stateless", default=None, help="Merge saved stateless arm JSON")
    ap.add_argument("--merge-not-attention", default=None, help="Merge saved not_attention arm JSON")
    ap.add_argument("--power-stateless", default=None, help="Optional power_stateless.json for PR table")
    ap.add_argument("--power-not-attention", default=None, help="Optional power_not_attention.json for PR table")
    ap.add_argument("--out", default="results/week2_comparison_report.json")
    ap.add_argument("--table-out", default="results/comparison_table.md")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    mode = args.mode or cfg["mode"]
    threshold = args.log_odds_threshold if args.log_odds_threshold is not None else cfg["log_odds_threshold"]
    default_tau = cfg["tau_semantic"] if args.hash_backend == "semantic" else cfg["tau_lsh"]
    tau_lsh = args.tau_lsh if args.tau_lsh is not None else default_tau
    pulse_k = args.pulse_k if args.pulse_k is not None else cfg["pulse_k"]
    model = args.model or cfg["model"]
    host = args.host or cfg["host"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)

    # Merge-only mode (used by run_benchmark.sh after power-wrapped arms finish)
    if args.merge_stateless or args.merge_not_attention:
        if not (args.merge_stateless and args.merge_not_attention):
            ap.error("Both --merge-stateless and --merge-not-attention are required when merging")
        a_raw = json.loads(Path(args.merge_stateless).read_text())
        b_raw = json.loads(Path(args.merge_not_attention).read_text())
        stateless_m = _extract_arm_metrics(a_raw, "stateless")
        na_m = _extract_arm_metrics(b_raw, "not_attention")
        power_a = _load_json_optional(args.power_stateless)
        power_b = _load_json_optional(args.power_not_attention)
        merged_cfg = dict(b_raw.get("config") or a_raw.get("config") or {})
        report = {
            "config": merged_cfg,
            "stateless": stateless_m,
            "not_attention": na_m,
            "power_stateless": power_a,
            "power_not_attention": power_b,
        }
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

        table = format_comparison_markdown(
            stateless_m,
            na_m,
            power_stateless=power_a,
            power_not_attention=power_b,
            meta=merged_cfg,
        )
        if args.table_out:
            tp = Path(args.table_out)
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_text(table)
        sys.stdout.write(table)
        return 0

    client = _build_client(args, cfg)
    try:
        if not args.mock:
            if not client.ping():
                print(
                    f"ERROR: Ollama not reachable at {host} (run `ollama serve` and `ollama pull {model}`)",
                    file=sys.stderr,
                )
                return 2
            if not client.has_model():
                print(
                    f"ERROR: Model `{model}` not found in Ollama (run `ollama pull {model}`)",
                    file=sys.stderr,
                )
                return 3

        if args.warmup_only:
            if not args.mock:
                ms = client.warmup()
                print(f"[week2] warmup complete ({ms:.1f} ms)", file=sys.stderr)
            return 0

        streams = load_streams(args.dataset, limit_streams=args.limit_streams)
        warmup_ms = None
        if not args.mock and not args.no_warmup:
            warmup_ms = round(float(client.warmup()), 2)
            if not args.quiet:
                print(f"[week2] warmup complete ({warmup_ms:.1f} ms)", file=sys.stderr)

        run_cfg = {
            "dataset": args.dataset,
            "model": model,
            "host": host,
            "mode": mode,
            "log_odds_threshold": threshold,
            "hash_backend": args.hash_backend,
            "tau_lsh": tau_lsh,
            "pulse_k": pulse_k,
            "verify_collisions": args.verify_collisions,
            "limit_streams": args.limit_streams,
            "seed": seed,
            "mock": args.mock,
            "warmup_ms": warmup_ms,
        }

        if args.only == "stateless":
            m = evaluate_stateless(streams, client, verbose=not args.quiet)
            payload = {"config": run_cfg, "arm": "stateless", "stateless": m, "metrics": m}
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n")
            print(json.dumps(m, indent=2))
            return 0

        if args.only == "not_attention":
            m = evaluate_not_attention(
                streams,
                client,
                hash_backend=args.hash_backend,
                tau_lsh=tau_lsh,
                pulse_k=pulse_k,
                verify_collisions=args.verify_collisions,
                seed=seed,
                verbose=not args.quiet,
            )
            payload = {"config": run_cfg, "arm": "not_attention", "not_attention": m, "metrics": m}
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n")
            print(json.dumps(m, indent=2))
            return 0

        # Both arms head-to-head
        stateless_m = evaluate_stateless(streams, client, verbose=not args.quiet)
        na_m = evaluate_not_attention(
            streams,
            client,
            hash_backend=args.hash_backend,
            tau_lsh=tau_lsh,
            pulse_k=pulse_k,
            verify_collisions=args.verify_collisions,
            seed=seed,
            verbose=not args.quiet,
        )
    except Exception as exc:
        from nonattention.clients.gemma_gate import ModelNotFoundError

        if isinstance(exc, ModelNotFoundError):
            print(f"ERROR: {exc} (run `ollama pull {model}`)", file=sys.stderr)
            return 3
        raise
    finally:
        if hasattr(client, "close"):
            client.close()

    report = {
        "config": run_cfg,
        "stateless": stateless_m,
        "not_attention": na_m,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    table = format_comparison_markdown(stateless_m, na_m, meta=run_cfg)
    if args.table_out:
        tp = Path(args.table_out)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(table)
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
