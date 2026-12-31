# token0-watchdog

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)
![Runtime: CPU-Only / Ollama](https://img.shields.io/badge/runtime-CPU--only%20%7C%20Ollama-16a34a.svg)
![Tests: 151 Passing](https://img.shields.io/badge/tests-151%20passing-22c55e.svg)

> Ignore by default. Wake on surprise.

![token0-watchdog: Ignore by default. Wake on surprise.](docs/assets/token0-watchdog-banner.png)

MIT-licensed Python library, CLI, and benchmark for running local open-weight models (Ollama) over security logs without running full chain-of-thought on every event. The Python package is `nonattention` and the CLI command is `nonattention-watchdog`.

I built this to test a practical question: how do you run a local LLM over continuous security logs without burning seconds of chain-of-thought on every routine event?

## Why

- **Regex is fast, but blind to paraphrases.** `sigma_regex` caught 100% of lexical policy violations in `0.02 ms` with `0%` false positives, and missed all 63 zero-keyword-overlap paraphrases (`0%`).
- **Local "thinking" models overthink routine logs.** Letting `gemma4:e4b` run chain-of-thought on every escalated event took `2,407.7 s` (`p50 1,698 ms`) and *hurt* accuracy (`55.0%` hard-negative FPR vs. `48.0%`).
- **Token-0 log-odds beats CoT.** Reading the first-token log-odds (`ln(p(ESCALATE)/p(PASS))` with `think=false, num_predict=1`) ran **2.66x faster** (`905.7 s`), cut completion tokens **86.7%** (`4,368` vs. `32,923`), raised Policy F1 (`79.0%` vs. `77.2%`), and lowered hard-negative FPR (`48.0%` vs. `55.0%`).
- **What did *not* win:** when all 10 policies fit inside one KV-cached system prompt and background logs are diverse, single-call `policy_prompted_e2b` (`200.1 s`) and `policy_prompted_e4b` (`443.1 s`, `6.0%` hard-negative FPR) beat the cascade on wall-clock speed, and `sigma_regex` still owns structured fields.

![Exp 07 Ablations: Token-0 vs CoT and Dropping Tier-1](benchmarks/results/exp07/exp07_ablation.svg)

Full write-up and methodology: [Why Turning Off "Thinking" Made My Local LLM Smarter](docs/blog_post_draft.md).

Related upstream fix: [google-gemma/gembassy#3](https://github.com/google-gemma/gembassy/pull/3) (disabling default Gemma 4 thinking in Ollama under tight token budgets).

```mermaid
flowchart LR
    A["Incoming Log / Trace"] --> B["Stage 0: CPU Embed + Top-k Policies"]
    B -->|"Familiar & Low Sim"| C["Skip (0 LLM Calls)"]
    B -->|"Novel / Policy Match"| D["Token-0 Log-Odds (think=false, 1 token)"]
    D -->|"PASS"| C
    D -->|"ESCALATE"| E["1-Line Audit Reason (/api/chat)"]
    E --> F["Policy Alert + ID + Signals"]
```

What is in this repo:
- A CPU-only Python library (`src/nonattention/`) wrapping Ollama models in two stages:
  1. Sensory gating: `all-minilm` novelty plus top-`k` policy matching for logs, and `PixelDiffGate` for video frames.
  2. Cognitive gating: first-token log-odds (`log(p(ESCALATE)/p(PASS))` with `num_predict=1, think=False`) instead of multi-second chain-of-thought decoding. Prose explanations run only when an alert fires.
- A multi-policy CLI and Docker container (`nonattention-watchdog`) with an offline `--mock` mode.
- A locked held-out benchmark (`Exp 07`) comparing five baselines (Sigma-style regex, BM25, embedding-only, KV-cached policy-prompted LLMs, and cascades) with automated anti-leakage tests.

Scope note: this is not a new neural architecture, a replacement for Transformers, or a production SIEM. It is code, measurements, and the failed runs left in plain sight.

---

## Quickstart (Offline `--mock`, No Ollama Needed)

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,bench,dev]"

# 1. Run the CPU-only test suite (0 skips, no Ollama needed)
pytest -v

# 2. Run the Watchdog CLI on the 120-event sample stream
nonattention-watchdog \
  --policies examples/enterprise_policies.yaml \
  --input examples/sample_enterprise_stream.jsonl \
  --mock \
  --alerts-out /tmp/watchdog_alerts.jsonl \
  --report-out /tmp/watchdog_report.md \
  --metrics-out /tmp/watchdog_metrics.json

# 3. Smoke-test the Exp 07 benchmark harness offline
MOCK=1 PYTHON=python3 ./benchmarks/text/run_exp07.sh
```

### Docker Quickstart (CPU-Only)

```bash
docker build -t nonattention-watchdog:0.1.0 .
docker run --rm -v "$(pwd)/results:/app/results" nonattention-watchdog:0.1.0 \
  --policies /app/examples/enterprise_policies.yaml \
  --input /app/examples/sample_enterprise_stream.jsonl \
  --mock \
  --alerts-out /app/results/alerts.jsonl \
  --report-out /app/results/report.md
```

Live Ollama and `docker-compose.yml` (`--profile ollama`) instructions are in [docs/watchdog.md](docs/watchdog.md). Design details and limitations are in [docs/architecture.md](docs/architecture.md).

---

## Held-Out Multi-Policy Benchmark (`Exp 07`)

`Exp 07` replaces my earlier synthetic single-policy experiments with:
- 10 active policies at the same time across CloudTrail (`CT-01..04`), Kubernetes Audit (`K8S-01..03`), and AI-agent / Linux tool traces (`AGT-01..03`).
- 66 background log templates across those three formats (plus an optional `--fetch-loghub` flag for Loghub slices).
- Disjoint `cal` (400 events) and held-out `test` (1,500 events) splits with SHA-256 verification and zero text overlap.
- 100 test positives (37 lexical, 63 zero-keyword-overlap paraphrases) and 100 hard negatives (benign lookalikes that share policy terms without violating the rule).
- Strict metrics: `TP` counts true policy violations only (never rule declarations or unrelated anomalies). Call counts include explain subcalls. Reports include prompt/completion tokens, p50/p95 latency, and 95% Wilson CIs.

### Reproduce Locally with Ollama

```bash
ollama pull all-minilm && ollama pull gemma4:e2b && ollama pull gemma4:e4b
PYTHON=python3 ./benchmarks/text/run_exp07.sh
```

### Live Apple M1 Results (`test` split, `n=1,500`, single run, no re-tuning)

Environment: `macOS-15.7.9-arm64`, Python `3.10.8`, `seed=2027`. Ollama SHA-256 digests:
- `all-minilm`: `1b226e2802db`
- `gemma4:e2b`: `45d11505b91d`
- `gemma4:e4b`: `eb2177adf764`

Full JSON and manifest: [exp07_report.json](benchmarks/results/exp07/exp07_report.json) · [repro_manifest.json](benchmarks/results/exp07/repro_manifest.json).

![Exp 07 Pareto: Policy F1 vs Wall-Clock Runtime](benchmarks/results/exp07/exp07_pareto.svg)

![Exp 07 Breakdown: Lexical vs Paraphrase Recall vs Hard-Negative FPR](benchmarks/results/exp07/exp07_breakdown.svg)

| Baseline | Policy F1 | Recall (95% CI) | Lex | Para | Prec | Hard-Neg FPR | BG FPR | Attr Acc | HTTP Calls | Tokens (P/C) | p50 / p95 ms | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sigma_regex` | 54.0% | 37.0% (28.2-46.8) | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 100.0% | 0 | 0/0 | 0.02 / 0.02 | 0.03 s |
| `bm25_lexical` | 14.4% | 9.0% (4.8-16.2) | 24.3% | 0.0% | 36.0% | 16.0% | 0.0% | 100.0% | 0 | 0/0 | 0.01 / 0.01 | 0.02 s |
| `embedding_only` | 12.5% | 100.0% (96.3-100.0) | 100.0% | 100.0% | 6.7% | 100.0% | 100.0% | 83.0% | 0 | 0/0 | 17.32 / 20.18 | 28.7 s |
| `policy_prompted_e2b` | 76.6% | 80.0% (71.1-86.7) | 73.0% | 84.1% | 73.4% | 29.0% | 0.0% | 0.0% | 1,500 | 692,843/1,500 | 132.3 / 160.2 | 200.1 s |
| `policy_prompted_e4b` | 77.5% | 67.0% (57.3-75.4) | 75.7% | 61.9% | 91.8% | 6.0% | 0.0% | 0.0% | 1,500 | 692,843/1,500 | 280.7 / 365.9 | 443.1 s |
| `nonattention_cascade` | 79.0% | 100.0% (96.3-100.0) | 100.0% | 100.0% | 65.4% | 48.0% | 0.4% | 34.0% | 2,668 | 463,876/4,368 | 485.2 / 964.4 | 905.7 s |
| **`cascade_no_tier1`** | **80.3%** | **100.0% (96.3-100.0)** | **100.0%** | **100.0%** | 67.1% | 47.0% | 0.15% | **100.0%** | 1,559 | **395,700/4,948** | 516.3 / 2457.0 | 911.8 s |
| `cascade_tier2_cot` | 77.2% | 100.0% (96.3-100.0) | 100.0% | 100.0% | 62.9% | 55.0% | 0.3% | 34.0% | 2,598 | 432,737/32,923 | 1697.6 / 2467.4 | 2,407.7 s |

### Four Takeaways

1. First-token gating beat CoT on speed and accuracy. Compared to `cascade_tier2_cot`, `nonattention_cascade` ran 2.66x faster (905.7 s vs. 2,407.7 s; p50 485 ms vs. 1,698 ms), used 86.7% fewer completion tokens (4,368 vs. 32,923), raised F1 from 77.2% to 79.0%, and lowered hard-negative FPR from 55.0% to 48.0%.
2. My Tier-1 (`gemma4:e2b`) gate hurt every metric. Dropping it (`cascade_no_tier1`) gave the highest F1 (80.3%), 100% recall (100/100), 100% policy attribution (up from 34.0%), 0.15% background FPR (2/1,300), 41.6% fewer HTTP calls (1,559 vs. 2,668), and 42.9% fewer prompt tokens than `policy_prompted_e4b` (395.7K vs. 692.8K).
3. Prototype skipping failed on diverse background logs. With 36 unseen test background templates exceeding `max_prototypes=24` and a tight `tau_embed=0.1847`, Stage-0 skipped only 6.0% (90/1,500) instead of Exp 06c's 78%. Single-call KV-cached `policy_prompted_e2b` (200.1 s, 76.6% F1) ran 4.5x faster and `policy_prompted_e4b` (443.1 s, 91.8% precision, 6.0% hard-negative FPR) ran 2.05x faster than `cascade_no_tier1` (911.8 s).
4. Regex still owns structured fields, and uncalibrated Tier-2 hurts precision. `sigma_regex` hit 100.0% lexical recall, 0.0% FPR, and 0.02 ms latency (0 LLM calls). `embedding_only` collapsed to 100.0% FPR across unseen background templates. `cascade_no_tier1` used an uncalibrated default Tier-2 cutoff (`log_odds >= 0.0`), giving 47.0% hard-negative FPR versus 6.0% for `cal`-calibrated `policy_prompted_e4b` (`log_odds >= 12.37`).

> Why I retired my earlier Exp 01-06c numbers:
> Those synthetic runs (`n=18` text violations; 120 PIL desk-camera frames) had small sample sizes, a 1-rule-per-stream `k=1` retrieval oracle, iteration on the same split across Exp 06, 06b, and 06c, a policy-blind baseline, and a metric bug that inflated precision from 85.0% (17/20 Tier-2 policy alerts) to 99.3%. On vision, 85.6% of the 18.9x energy drop came from turning off uncapped `<|channel>` thinking, not from pixel gating. The full breakdown is in [docs/blog_post_draft.md](docs/blog_post_draft.md).

---

## Longer-Term Direction

The broader idea behind inhibitory-first AI is pushing surprise gating inside small cache-resident weights alongside ternary quantization and subtractive attention. None of that is implemented in this repo. Everything here runs on top of existing open-weight models.

---

## Looking for Real Streams to Test

Synthetic and template logs only tell part of the story. Before writing more code, I want to test how this behaves (and where regex or embeddings already solve the job) on real streams in three settings:

1. Air-gapped or zero-egress VPCs and infra logs, where cloud LLM APIs are banned and per-node GPUs are not budgeted.
2. High-volume AI-agent or MCP tool-call traces, where regex misses paraphrased breaches and calling an LLM on every call breaks latency or compute limits.
3. Compliance and audit-trail workflows (for example EU AI Act Art. 50, SOC2, or HIPAA) that need reproducible records explaining why an event was flagged or skipped.

- Public: open the [Benchmark Your Own Anonymized Stream](https://github.com/kirill-developer/token0-watchdog/issues/new?template=real-world-stream.yml) issue template (never post secrets or PII).
- Private or regulated environments: if you cannot post log shapes on GitHub, use the contact email on my GitHub profile (or open a metadata-only GitHub Discussion). You can run the offline `nonattention-watchdog` container inside your own VPC and share only the summary metrics JSON and failure cases.

## License

MIT. Copyright (c) 2026 Kirill Izmikov. See [LICENSE](LICENSE). Repository: [github.com/kirill-developer/token0-watchdog](https://github.com/kirill-developer/token0-watchdog). Security reports: [SECURITY.md](SECURITY.md).
