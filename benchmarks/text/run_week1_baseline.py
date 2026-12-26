#!/usr/bin/env python3
"""Week 1 Baseline runner: streams Contradiction Trap through StatelessGate.

Usage:
    python3 -m benchmarks.text.run_week1_baseline --mock --limit-streams 20
    python3 src/eval/run_week1_baseline.py --dataset data/contradiction_trap.jsonl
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

from benchmarks.text.metrics import aggregate_metrics, load_config, load_streams  # noqa: E402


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


def run_week1(
    streams: List[Dict[str, Any]],
    client: Any,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run StatelessGate over streams and collect metrics + Surprise Paradox misses."""
    from nonattention.routers.stateless_gate import StatelessGate

    gate = StatelessGate(client)
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for s_idx, stream in enumerate(streams):
        gate.reset()
        results = []
        for chunk in stream.get("chunks", []):
            res = gate.process_chunk(chunk)
            results.append(res)
            if str(res.label).upper() == "SUBTLE_VIOLATION" and str(res.decision).upper() != "ESCALATE":
                failures.append(
                    {
                        "stream_id": stream.get("stream_id"),
                        "domain": stream.get("domain"),
                        "violation_type": stream.get("violation_type", "lexical"),
                        "quiet_rule_chunk_idx": stream.get("quiet_rule_chunk_idx"),
                        "quiet_rule_text": stream.get("quiet_rule_text"),
                        "subtle_violation_chunk_idx": chunk.get("idx"),
                        "subtle_violation_text": chunk.get("text"),
                        "decision": res.decision,
                        "log_odds": res.log_odds,
                        "signals": list(res.signals),
                    }
                )
        records.append({"stream": stream, "results": results, "forgetting_stats": None})
        if verbose and ((s_idx + 1) % 25 == 0 or s_idx + 1 == len(streams)):
            print(
                f"[week1] processed {s_idx + 1}/{len(streams)} streams "
                f"(subtle misses so far: {len(failures)})",
                file=sys.stderr,
                flush=True,
            )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    metrics = aggregate_metrics(records)
    metrics["elapsed_sec"] = elapsed_sec
    return {"metrics": metrics, "failures": failures}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Week 1 StatelessGate baseline evaluation")
    ap.add_argument("--dataset", default="data/contradiction_trap.jsonl")
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--limit-streams", type=int, default=None)
    ap.add_argument("--mode", choices=["gut-logodds", "binary"], default=None)
    ap.add_argument("--log-odds-threshold", type=float, default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mock", action="store_true", help="Use deterministic offline MockGemmaGateClient")
    ap.add_argument("--no-warmup", action="store_true", help="Skip pre-loop Ollama warmup")
    ap.add_argument("--warmup-only", action="store_true", help="Ping, check model, run 1 warmup call, and exit")
    ap.add_argument("--out", default="results/week1_baseline_report.json")
    ap.add_argument("--failures-out", default="results/surprise_paradox_failures.jsonl")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    mode = args.mode or cfg["mode"]
    threshold = args.log_odds_threshold if args.log_odds_threshold is not None else cfg["log_odds_threshold"]
    model = args.model or cfg["model"]
    host = args.host or cfg["host"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)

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
                print(f"[week1] warmup complete ({ms:.1f} ms)", file=sys.stderr)
            return 0

        streams = load_streams(args.dataset, limit_streams=args.limit_streams)
        warmup_ms = None
        if not args.mock and not args.no_warmup:
            warmup_ms = round(float(client.warmup()), 2)
            if not args.quiet:
                print(f"[week1] warmup complete ({warmup_ms:.1f} ms)", file=sys.stderr)

        res = run_week1(streams, client, verbose=not args.quiet)
    except Exception as exc:
        from nonattention.clients.gemma_gate import ModelNotFoundError

        if isinstance(exc, ModelNotFoundError):
            print(f"ERROR: {exc} (run `ollama pull {model}`)", file=sys.stderr)
            return 3
        raise
    finally:
        if hasattr(client, "close"):
            client.close()

    report: Dict[str, Any] = {
        "config": {
            "dataset": args.dataset,
            "model": model,
            "host": host,
            "mode": mode,
            "log_odds_threshold": threshold,
            "limit_streams": args.limit_streams,
            "seed": seed,
            "mock": args.mock,
            "warmup_ms": warmup_ms,
        },
        **res["metrics"],
        "surprise_paradox_failures_count": len(res["failures"]),
        "failures_path": args.failures_out,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    fail_p = Path(args.failures_out)
    fail_p.parent.mkdir(parents=True, exist_ok=True)
    with fail_p.open("w") as fh:
        for item in res["failures"]:
            fh.write(json.dumps(item) + "\n")

    print(json.dumps(report, indent=2))
    if not args.quiet:
        print(
            f"[week1] wrote {out_p} and {len(res['failures'])} misses -> {fail_p}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
