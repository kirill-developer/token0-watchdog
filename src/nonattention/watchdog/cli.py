"""CLI entrypoint for the deployable VPC Compliance Watchdog (`python3 -m nonattention.watchdog`)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from nonattention.clients.gemma_gate import GemmaGateClient, MockGemmaGateClient, ModelNotFoundError
from nonattention.clients.tier2_verifier import MockTier2PolicyVerifier, Tier2PolicyVerifier
from nonattention.memory.embedding_constraints import (
    EmbedModelNotFoundError,
    MockEmbedder,
    OllamaEmbedder,
)
from nonattention.watchdog.engine import ComplianceWatchdog, deliver_webhook, render_markdown_report
from nonattention.watchdog.log_ingest import iter_events
from nonattention.watchdog.policy_loader import load_policies


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m nonattention.watchdog",
        description=(
            "VPC Compliance Watchdog: 3-tier inhibitory monitoring across "
            "AWS CloudTrail, Kubernetes Audit, and AI-Agent tool logs."
        ),
    )
    p.add_argument("--policies", required=True, help="Path to policies YAML or JSON file.")
    p.add_argument(
        "--input",
        default="-",
        help="Input audit log file path (JSONL, CloudTrail JSON, text) or '-' for stdin.",
    )
    p.add_argument("--alerts-out", default=None, help="Optional JSONL path for structured alerts.")
    p.add_argument("--report-out", default=None, help="Optional Markdown path for CISO audit report.")
    p.add_argument("--metrics-out", default=None, help="Optional JSON path for run summary metrics.")
    p.add_argument("--top-k-policies", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--violation-examples", type=int, default=0)
    p.add_argument("--tau-novelty", type=float, default=0.16)
    p.add_argument("--tau-tier2-novelty", type=float, default=0.20)
    p.add_argument("--tau-embed", type=float, default=0.25)
    p.add_argument("--model", default="gemma4:e2b", help="Tier-1 local Ollama model.")
    p.add_argument("--embed-model", default="all-minilm", help="Stage-0 local Ollama embed model.")
    p.add_argument("--verifier-model", default="gemma4:e4b", help="Tier-2 local Ollama verifier.")
    p.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama server URL (defaults to OLLAMA_HOST or http://localhost:11434).",
    )
    p.add_argument("--webhook-url", default=None, help="Optional webhook URL to POST alerts JSON.")
    p.add_argument("--mock", action="store_true", help="Run deterministic offline mock models.")
    p.add_argument("--quiet", action="store_true", help="Suppress Markdown report on stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        policies = load_policies(args.policies)
    except (ValueError, OSError) as exc:
        print(f"ERROR: failed to load policies: {exc}", file=sys.stderr)
        return 1

    if args.mock:
        client = MockGemmaGateClient(mode="gut-logodds", log_odds_threshold=-2.0)
        embedder = MockEmbedder(dim=128)
        verifier = MockTier2PolicyVerifier(fast_screen=True, log_odds_threshold=0.0)
    else:
        client = GemmaGateClient(
            model=args.model,
            host=args.host,
            mode="gut-logodds",
            log_odds_threshold=-2.0,
        )
        embedder = OllamaEmbedder(model=args.embed_model, host=args.host)
        verifier = Tier2PolicyVerifier(
            model=args.verifier_model,
            host=args.host,
            allow_thinking=False,
            fast_screen=True,
            log_odds_threshold=0.0,
        )
        if not client.ping():
            print(
                f"ERROR: Ollama not reachable at {args.host}. "
                f"Start Ollama (`ollama serve`) and pull: "
                f"`ollama pull {args.embed_model} && ollama pull {args.model} && ollama pull {args.verifier_model}`",
                file=sys.stderr,
            )
            client.close()
            embedder.close()
            verifier.close()
            return 2
        missing = []
        if not embedder.has_model():
            missing.append(args.embed_model)
        if not client.has_model():
            missing.append(args.model)
        if not verifier.has_model():
            missing.append(args.verifier_model)
        if missing:
            cmds = " && ".join(f"ollama pull {m}" for m in missing)
            print(
                f"ERROR: Missing Ollama model(s) at {args.host}: {', '.join(missing)}. Run: {cmds}",
                file=sys.stderr,
            )
            client.close()
            embedder.close()
            verifier.close()
            return 3

    try:
        watchdog = ComplianceWatchdog(
            policies=policies,
            client=client,
            embedder=embedder,
            verifier=verifier,
            tau_novelty=args.tau_novelty,
            tau_tier2_novelty=args.tau_tier2_novelty,
            tau_embed=args.tau_embed,
            top_k_policies=args.top_k_policies,
            batch_size=args.batch_size,
            violation_examples=args.violation_examples,
        )
        summary, alerts = watchdog.run(iter_events(args.input))
    except (ModelNotFoundError, EmbedModelNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
        if hasattr(embedder, "close"):
            embedder.close()
        verifier.close()

    report_md = render_markdown_report(summary, alerts)

    if args.alerts_out:
        p_alerts = Path(args.alerts_out)
        p_alerts.parent.mkdir(parents=True, exist_ok=True)
        with p_alerts.open("w", encoding="utf-8") as fh:
            for alert in alerts:
                fh.write(json.dumps(alert, ensure_ascii=False) + "\n")

    if args.report_out:
        p_rep = Path(args.report_out)
        p_rep.parent.mkdir(parents=True, exist_ok=True)
        p_rep.write_text(report_md, encoding="utf-8")

    if args.metrics_out:
        p_met = Path(args.metrics_out)
        p_met.parent.mkdir(parents=True, exist_ok=True)
        p_met.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.webhook_url and alerts:
        try:
            deliver_webhook(args.webhook_url, alerts)
        except Exception as exc:
            print(f"WARNING: webhook delivery failed: {exc}", file=sys.stderr)

    if not args.quiet:
        print(report_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
