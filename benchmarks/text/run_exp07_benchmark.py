#!/usr/bin/env python3
"""Exp 07 held-out multi-policy compliance benchmark runner (5 fair baselines + 2 ablations).

Calibrates every threshold strictly on `cal.jsonl` and evaluates once on held-out `test.jsonl`.
Supports fast offline `--mock` mode (<10s, for CI) and live Ollama mode (captures model SHA-256
digests, environment info, git SHA, and dataset hashes into `repro_manifest.json`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from benchmarks.text.exp07_dataset import DEFAULT_POLICIES_PATH, write_exp07_dataset
from benchmarks.text.make_exp07_charts import (
    build_exp07_ablation_svg,
    build_exp07_breakdown_svg,
    build_exp07_pareto_svg,
)
from benchmarks.text.metrics import compute_exp07_metrics
from nonattention.clients.gemma_gate import GemmaGateClient, MockGemmaGateClient
from nonattention.clients.tier2_verifier import MockTier2PolicyVerifier, Tier2PolicyVerifier
from nonattention.memory.embedding_constraints import MockEmbedder, OllamaEmbedder
from nonattention.routers.baselines import (
    Bm25PolicyBaseline,
    EmbeddingOnlyBaseline,
    NonAttentionCascadeBaseline,
    PolicyPromptedLlmBaseline,
    SigmaRegexBaseline,
)
from nonattention.watchdog.policy_loader import load_policies


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3)
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def _ollama_model_digests(host: str, wanted: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=5.0)
        if resp.status_code != 200:
            return out
        for m in resp.json().get("models", []):
            name = str(m.get("name") or m.get("model") or "")
            for w in wanted:
                if name == w or name == f"{w}:latest":
                    out[w] = str(m.get("digest", ""))
    except Exception:
        pass
    return out


def format_exp07_markdown(
    results: dict[str, dict[str, Any]],
    *,
    is_mock: bool = False,
) -> str:
    header = (
        "| Baseline | Policy F1 | Recall (95% CI) | Lex | Para | Prec | Hard-Neg FPR | "
        "BG FPR | Attr Acc | HTTP Calls | Tokens (P/C) | p50 / p95 ms |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for name, m in results.items():
        ci = m.get("policy_recall_ci95", [0.0, 0.0])
        lines.append(
            f"| `{name}` | {m['policy_f1_pct']:.1f}% | "
            f"{m['policy_recall_pct']:.1f}% ({ci[0]:.1f}-{ci[1]:.1f}) | "
            f"{m['lexical_recall_pct']:.1f}% | {m['paraphrase_recall_pct']:.1f}% | "
            f"{m['policy_precision_pct']:.1f}% | {m['hard_negative_fpr_pct']:.1f}% | "
            f"{m['background_fpr_pct']:.1f}% | {m['policy_attribution_accuracy_pct']:.1f}% | "
            f"{m['true_http_llm_calls']} | "
            f"{m['total_prompt_tokens']}/{m['total_completion_tokens']} | "
            f"{m['p50_latency_ms']:.2f} / {m['p95_latency_ms']:.2f} |"
        )
    if is_mock:
        lines.append("")
        lines.append(
            "> **MOCK MODE:** Synthetic offline mock clients ran for CI/schema validation only. "
            "Do NOT cite these numbers as model performance."
        )
    return "\n".join(lines) + "\n"


class _CachedEmbedder:
    """Cache (vec, first_measured_embed_ms) across baselines to skip duplicate HTTP embeds."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._cache: dict[str, tuple[Any, float]] = {}

    def embed(self, text: str) -> tuple[Any, float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        res = self._inner.embed(text)
        self._cache[text] = res
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _write_outputs(
    out_dir: Path,
    repro_manifest: dict[str, Any],
    calibration_by_baseline: dict[str, dict[str, Any]],
    metrics_by_baseline: dict[str, dict[str, Any]],
    *,
    mock: bool,
) -> dict[str, Any]:
    report = {
        "repro_manifest": repro_manifest,
        "calibration": calibration_by_baseline,
        "metrics": metrics_by_baseline,
    }
    (out_dir / "repro_manifest.json").write_text(json.dumps(repro_manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "exp07_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "exp07_summary.md").write_text(
        format_exp07_markdown(metrics_by_baseline, is_mock=mock), encoding="utf-8"
    )
    (out_dir / "exp07_pareto.svg").write_text(
        build_exp07_pareto_svg(metrics_by_baseline, is_mock=mock), encoding="utf-8"
    )
    (out_dir / "exp07_breakdown.svg").write_text(
        build_exp07_breakdown_svg(metrics_by_baseline, is_mock=mock), encoding="utf-8"
    )
    (out_dir / "exp07_ablation.svg").write_text(
        build_exp07_ablation_svg(metrics_by_baseline, is_mock=mock), encoding="utf-8"
    )
    return report


def run_benchmark(
    *,
    data_dir: Path,
    out_dir: Path,
    policies_path: Path = DEFAULT_POLICIES_PATH,
    host: str = "http://localhost:11434",
    embed_model: str = "all-minilm",
    tier1_model: str = "gemma4:e2b",
    tier2_model: str = "gemma4:e4b",
    seed: int = 2027,
    mock: bool = False,
    skip_ablations: bool = False,
    resume: bool = False,
    cal_bg: int = 340,
    test_bg: int = 1300,
) -> dict[str, Any]:
    cal_path = data_dir / "cal.jsonl"
    test_path = data_dir / "test.jsonl"
    if not (cal_path.is_file() and test_path.is_file()):
        write_exp07_dataset(
            data_dir,
            seed=seed,
            policies_path=policies_path,
            cal_bg_count=cal_bg,
            test_bg_count=test_bg,
        )

    policies = load_policies(policies_path)
    cal_events = _load_jsonl(cal_path)
    test_events = _load_jsonl(test_path)

    cal_sha = _sha256_file(cal_path)
    test_sha = _sha256_file(test_path)
    pol_sha = _sha256_file(policies_path)

    if mock:
        base_embedder: Any = MockEmbedder(dim=128)
        e2b_client: Any = MockGemmaGateClient(model=f"mock-{tier1_model}")
        e4b_prompt_client: Any = MockGemmaGateClient(model=f"mock-{tier2_model}")
        t2_fast: Any = MockTier2PolicyVerifier(model=f"mock-{tier2_model}", fast_screen=True)
        t2_no_t1: Any = MockTier2PolicyVerifier(model=f"mock-{tier2_model}", fast_screen=True)
        t2_cot: Any = MockTier2PolicyVerifier(model=f"mock-{tier2_model}", fast_screen=False)
    else:
        base_embedder = OllamaEmbedder(model=embed_model, host=host)
        e2b_client = GemmaGateClient(model=tier1_model, host=host, seed=seed)
        e4b_prompt_client = GemmaGateClient(model=tier2_model, host=host, seed=seed)
        t2_fast = Tier2PolicyVerifier(model=tier2_model, host=host, fast_screen=True)
        t2_no_t1 = Tier2PolicyVerifier(model=tier2_model, host=host, fast_screen=True)
        t2_cot = Tier2PolicyVerifier(model=tier2_model, host=host, fast_screen=False)

    embedder = _CachedEmbedder(base_embedder)

    baselines: list[Any] = [
        SigmaRegexBaseline(),
        Bm25PolicyBaseline(),
        EmbeddingOnlyBaseline(embedder=embedder),
        PolicyPromptedLlmBaseline(client=e2b_client, name="policy_prompted_e2b"),
        PolicyPromptedLlmBaseline(client=e4b_prompt_client, name="policy_prompted_e4b"),
        NonAttentionCascadeBaseline(
            client=e2b_client,
            embedder=embedder,
            verifier=t2_fast,
            name="nonattention_cascade",
            batch_size=0,
        ),
    ]
    if not skip_ablations:
        baselines.extend(
            [
                NonAttentionCascadeBaseline(
                    client=e2b_client,
                    embedder=embedder,
                    verifier=t2_no_t1,
                    name="cascade_no_tier1",
                    batch_size=0,
                    skip_tier1=True,
                ),
                NonAttentionCascadeBaseline(
                    client=e2b_client,
                    embedder=embedder,
                    verifier=t2_cot,
                    name="cascade_tier2_cot",
                    batch_size=0,
                ),
            ]
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    arms_dir = out_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    repro_manifest = {
        "benchmark": "exp07_multi_policy_compliance",
        "mock": mock,
        "seed": seed,
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "models": {
            "embed": embed_model,
            "tier1": tier1_model,
            "tier2": tier2_model,
            "digests": {} if mock else _ollama_model_digests(host, [embed_model, tier1_model, tier2_model]),
        },
        "dataset": {
            "policies_sha256": pol_sha,
            "cal_sha256": cal_sha,
            "test_sha256": test_sha,
            "cal_events": len(cal_events),
            "test_events": len(test_events),
        },
    }

    metrics_by_baseline: dict[str, dict[str, Any]] = {}
    calibration_by_baseline: dict[str, dict[str, Any]] = {}
    total_arms = len(baselines)

    for idx, b in enumerate(baselines, 1):
        ckpt_path = arms_dir / f"{b.name}.json"
        if resume and ckpt_path.is_file():
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                ckpt.get("mock") == mock
                and ckpt.get("cal_sha256") == cal_sha
                and ckpt.get("test_sha256") == test_sha
                and ckpt.get("policies_sha256") == pol_sha
            ):
                metrics_by_baseline[b.name] = ckpt["metrics"]
                calibration_by_baseline[b.name] = ckpt["calibration"]
                m = ckpt["metrics"]
                print(
                    f"[{idx}/{total_arms}] {b.name} RESUMED | "
                    f"F1={m['policy_f1_pct']:.1f}% Recall={m['policy_recall_pct']:.1f}% "
                    f"Calls={m['true_http_llm_calls']} Tokens={m['total_prompt_tokens']}/{m['total_completion_tokens']}",
                    flush=True,
                )
                continue

        arm_t0 = time.perf_counter()
        print(f"[{idx}/{total_arms}] Running {b.name}...", flush=True)

        def _progress(phase: str, done: int, total: int, _name: str = b.name, _t0: float = arm_t0) -> None:
            elapsed = time.perf_counter() - _t0
            print(f"    [{_name}] {phase}: {done}/{total} ({elapsed:.1f}s)", flush=True)

        try:
            cal_info = b.fit_calibration(cal_events, policies, progress_cb=_progress)
        except TypeError:
            cal_info = b.fit_calibration(cal_events, policies)

        try:
            out = b.predict(test_events, policies, progress_cb=_progress)
        except TypeError:
            out = b.predict(test_events, policies)

        m = compute_exp07_metrics(
            out.records,
            latencies_ms=out.latencies_ms,
            llm_calls=out.llm_calls,
            tier1_calls=out.tier1_calls,
            tier2_screen_calls=out.tier2_screen_calls,
            tier2_explain_calls=out.tier2_explain_calls,
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
            wall_clock_sec=out.wall_clock_sec,
        )
        metrics_by_baseline[b.name] = m
        calibration_by_baseline[b.name] = cal_info

        ckpt_payload = {
            "name": b.name,
            "mock": mock,
            "cal_sha256": cal_sha,
            "test_sha256": test_sha,
            "policies_sha256": pol_sha,
            "calibration": cal_info,
            "metrics": m,
        }
        ckpt_path.write_text(json.dumps(ckpt_payload, indent=2) + "\n", encoding="utf-8")
        _write_outputs(out_dir, repro_manifest, calibration_by_baseline, metrics_by_baseline, mock=mock)

        arm_elapsed = time.perf_counter() - arm_t0
        print(
            f"[{idx}/{total_arms}] {b.name} DONE in {arm_elapsed:.1f}s | "
            f"F1={m['policy_f1_pct']:.1f}% Recall={m['policy_recall_pct']:.1f}% "
            f"Calls={m['true_http_llm_calls']} Tokens={m['total_prompt_tokens']}/{m['total_completion_tokens']}",
            flush=True,
        )

    return _write_outputs(out_dir, repro_manifest, calibration_by_baseline, metrics_by_baseline, mock=mock)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Exp 07 held-out multi-policy benchmark.")
    ap.add_argument("--data-dir", type=Path, default=Path("benchmarks/text/data/exp07"))
    ap.add_argument("--out-dir", type=Path, default=Path("benchmarks/results/exp07"))
    ap.add_argument("--policies", type=Path, default=DEFAULT_POLICIES_PATH)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--embed-model", default="all-minilm")
    ap.add_argument("--tier1-model", default="gemma4:e2b")
    ap.add_argument("--tier2-model", default="gemma4:e4b")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from matching checkpoints in out_dir/arms/.")
    ap.add_argument("--cal-bg", type=int, default=340)
    ap.add_argument("--test-bg", type=int, default=1300)
    args = ap.parse_args(argv)

    run_benchmark(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        policies_path=args.policies,
        host=args.host,
        embed_model=args.embed_model,
        tier1_model=args.tier1_model,
        tier2_model=args.tier2_model,
        seed=args.seed,
        mock=args.mock,
        skip_ablations=args.skip_ablations,
        resume=args.resume,
        cal_bg=args.cal_bg,
        test_bg=args.test_bg,
    )
    print(f"Wrote Exp 07 artifacts to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
