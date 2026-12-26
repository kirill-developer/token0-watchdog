# Why Turning Off "Thinking" Made My Local LLM Smarter

*Benchmarking first-token logprobs, cascades, and regex across 1,500 local security logs on an Apple M1.*

*By Kirill Izmikov · Code and benchmark: [github.com/kirill-developer/token0-watchdog](https://github.com/kirill-developer/token0-watchdog)*

*Live measurements: Apple M1 (`macOS-15.7.9-arm64`), Python `3.10.8`, `seed=2027`, pinned Ollama SHA-256 digests (`all-minilm` `1b226e2802db`, `gemma4:e2b` `45d11505b91d`, `gemma4:e4b` `eb2177adf764`). Single-shot held-out `test` split (`n=1,500`), zero re-tuning.*

---

## 1. The Question

People often celebrate "$0 cloud API cost" when running local LLMs on continuous streams like security logs, Kubernetes audits, AI-agent tool calls, or camera feeds. Zero API cost is not zero compute. Polling a local model on every routine event streams gigabytes of weights across memory bandwidth just to say nothing happened.

Over the past few weeks I built **token0-watchdog** (Python package: `nonattention`), a small MIT-licensed cascade for local Ollama models:
- Sensory gating: cheap CPU pre-gates (`all-minilm` novelty plus top-`k` policy matching for logs; pixel diff for frames) skip familiar routine events before waking an LLM.
- Cognitive gating: first-token log-odds (`ln(p(ESCALATE)/p(PASS))` at `num_predict=1, think=false`) skips multi-second chain-of-thought decoding and only generates a prose explanation when an alert fires.

This is not a new neural architecture. It is a Python wrapper around existing open-weight models (`all-minilm`, `gemma4:e2b`, `gemma4:e4b`). The question I wanted to answer honestly is simple:

> When does a cascade actually beat both (1) cheap rules/embeddings and (2) just prompting a small local LLM directly?

---

## 2. Turning Off Thinking at Token 0

The most useful surprise from my early runs happened on `gemma4:e2b`. When I asked for a one-word `PASS` or `ALERT` classification without disabling thinking, the model spent 12-17 seconds generating hidden `<|channel>` chain-of-thought tokens. Worse, it talked itself out of flagging events that its own first-token logprobs already separated cleanly.

Stopping at Token 0 (`num_predict=1, think=false, logprobs=true, top_logprobs=10`) and thresholding `ln(p(ALERT)/p(PASS))` removed the flickering and ran about 7-8x faster.

I hit the same default-thinking trap in Ollama's Gemma 4 runner outside this benchmark and upstreamed the fix in [google-gemma/gembassy#3](https://github.com/google-gemma/gembassy/pull/3).

One honest caveat on my early vision micro-bench (Exp 01-03): it only had 120 synthetic PIL frames and 2 events. Once I broke down the headline 18.9x energy drop (`6,663.1 J -> 352.0 J`), 85.6% of it (`6,663.1 J -> 960.5 J`) came from turning off uncapped thinking, not from pixel gating.

---

## 3. What Failed First (and Why I Dropped My "100% Recall" Number)

Before building a clean held-out benchmark, I audited my own code and earlier experiments. Publishing only the good run would have been misleading.

### Failure 1 (Exp 06): 7.4x Slower and +480% Energy
My first 3-tier cascade alternated `gemma4:e2b` and `gemma4:e4b` per event on a 16 GB Apple M1. On unified memory, Ollama reloaded 7-9 GB of weights back and forth constantly. Energy jumped from `2,206.0 J` to `12,792.4 J` (+480%), wall-clock time got 7.4x worse, and structured `reason=Forbidden` tokens polluted the rule table (0/6 recall on Kubernetes audit logs).

### Failure 2 (Exp 06b): Batching Helped, Energy Still +25.5%
Deferring Tier-2 candidates into one contiguous batch stopped the weight-swap thrashing and cut energy 79% compared to Exp 06. Still, cosine similarity between English policy sentences and `key=value` log lines worked poorly (11/18 recall), and generating prose `/api/chat` explanations for every candidate left total energy 25.5% higher than the baseline.

### Why I Retired Exp 06c's "100% Recall / 99.3% Precision"
Exp 06c looked great on paper (`18/18` recall, `99.3%` precision, `-69.9%` calls, `-30.3%` energy). Reading the code line by line turned up five flaws:

1. Tiny synthetic sample (`n=18` violations) with 7 noise templates. A prototype bank memorizes 7 clean templates in under 15 events.
2. A 1-rule-per-stream `k=1` retrieval cheat. `stage0_gate.py` called `query_top_k(text, k=1)` regardless of cosine threshold. With only 1 rule indexed per stream, `k=1` acted like an oracle even at cosine `0.10`.
3. Same-split iteration. All three fixes across Exp 06, 06b, and 06c came from inspecting failures on the same 18 test streams.
4. A weak baseline. Comparing a policy-aware 4B cascade against a policy-blind 2B baseline (`1/18` recall) says nothing about regex, BM25, embeddings, or a policy-prompted small LLM.
5. Metric bugs and power variance:
   - `metrics.py` counted any `label != "NOISE"` escalation as a TP, so 10 rule declarations and 2 misattributed anomalies inflated Tier-2 policy precision from `17/20 = 85.0%` to `99.34%`.
   - `tier2_calls` dropped 20 `/api/chat` explain subcalls (true HTTP calls were 561, not 541).
   - `gemma_gate.py` skipped `think: false` in `gut-logodds` mode and had no empty-logprob guard.
   - Single-run M1 `powermetrics` energy shifted 16.8% between identical Stateless runs (`2,173.3 J` vs. `2,539.1 J`), turning `-30.3%` into `-18.6%` against the lower run.

I fixed those bugs in `src/nonattention/` and stopped citing Exp 06c as a performance result.

---

## 4. The Clean Held-Out Benchmark (`Exp 07`)

To get an honest answer, I built `Exp 07` (`benchmarks/text/exp07_dataset.py` and `benchmarks/text/run_exp07_benchmark.py`):
- 10 active policies at once across CloudTrail, Kubernetes Audit, and AI-agent / Linux tool traces.
- 66 background log templates (plus an optional `--fetch-loghub` loader for MIT/Apache Loghub slices).
- Locked disjoint splits (`cal=400`, held-out `test=1,500`, SHA-256 manifest, automated zero-overlap check).
- 100 test positives (37 lexical, 63 zero-keyword-overlap paraphrases) and 100 hard negatives (benign near-misses sharing policy terms without violating the rule).
- Five baselines plus two ablations, calibrated on `cal` only:
  1. `sigma_regex`: hand-written field/regex rules (0 LLM calls).
  2. `bm25_lexical`: zero-shot BM25 against policy texts (0 LLM calls).
  3. `embedding_only`: `all-minilm` policy cosine plus novelty (0 LLM calls).
  4. `policy_prompted_e2b` and `policy_prompted_e4b`: all 10 policies inside Ollama's `system` prompt (KV prefix cached), Token-0 `think=false`.
  5. `nonattention_cascade`: Stage-0, Tier-1 `e2b`, and batched Tier-2 `e4b` multi-policy Token-0 screen with explain-on-escalate (plus `cascade_no_tier1` and `cascade_tier2_cot`).

### Results (`test` split, `n=1,500` events, single run on Apple M1)

![Exp 07 Pareto: Policy F1 vs Wall-Clock Runtime](../benchmarks/results/exp07/exp07_pareto.svg)

![Exp 07 Breakdown: Lexical vs Paraphrase Recall vs Hard-Negative FPR](../benchmarks/results/exp07/exp07_breakdown.svg)

![Exp 07 Ablations: Token-0 vs CoT and Dropping Tier-1](../benchmarks/results/exp07/exp07_ablation.svg)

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

### Four Findings

1. First-token gating beat CoT on speed and accuracy. Compared to `cascade_tier2_cot`, `nonattention_cascade` ran 2.66x faster (905.7 s vs. 2,407.7 s; p50 485 ms vs. 1,698 ms), used 86.7% fewer completion tokens (4,368 vs. 32,923), improved Policy F1 (79.0% vs. 77.2%), and cut hard-negative FPR (48.0% vs. 55.0%). Delaying prose generation until an escalation fires pays off even with multiple policies.
2. My Tier-1 (`gemma4:e2b`) gate made every metric worse. Removing it (`cascade_no_tier1`) gave the best F1 (80.3%), 100% recall (100/100), 100% policy attribution (up from 34.0%), only 2/1,300 (0.15%) background false positives, 41.6% fewer HTTP calls (1,559 vs. 2,668), and 42.9% fewer prompt tokens than `policy_prompted_e4b` (395.7K vs. 692.8K). On the full cascade, Tier-1 caught violations as generic anomalies and dropped the policy ID.
3. Prototype skipping broke on diverse unseen logs. Retiring the 7-template Exp 06 toy exposed the real bottleneck. With 36 unseen test background templates exceeding `max_prototypes=24` and a conservative `tau_embed=0.1847`, Stage-0 skipped only 6.0% (90/1,500) instead of 78%. Even though `cascade_no_tier1` sent 42.9% fewer prompt tokens than `policy_prompted_e4b`, single-call KV-cached `policy_prompted_e2b` (200.1 s, 76.6% F1) ran 4.5x faster and `policy_prompted_e4b` (443.1 s, 91.8% precision, 6.0% hard-negative FPR) ran 2.05x faster than `cascade_no_tier1` (911.8 s). When all policies fit in one cached system prompt, a pre-gate that only drops 6% of traffic loses on wall-clock time.
4. Regex still wins structured fields, and uncalibrated Tier-2 struggles on hard negatives. `sigma_regex` caught 100.0% of lexical violations with 0.0% FPR in 0.02 ms (0 LLM calls), and missed all 63 paraphrases. `bm25_lexical` scored 14.4% F1, and `embedding_only` collapsed to 100.0% FPR on unseen background templates (12.5% F1). Meanwhile, `cascade_no_tier1` used an uncalibrated default Tier-2 cutoff (`log_odds >= 0.0`) and hit 47.0% hard-negative FPR (47/100), versus 6.0% for `cal`-calibrated `policy_prompted_e4b` (`log_odds >= 12.37`). The obvious next fix (left undone here to keep the test single-shot) is calibrating Tier-2's `log_odds` threshold on `cal` and raising `RoutinePrototypeBank` capacity.

---

## 5. Limits & How to Reproduce

- Single-laptop measurements: live runs used an Apple M1 (16 GB). Optional `powermetrics` energy readings reflect laptop SoC power, not datacenter GPU or x86 cloud costs.
- No production customer logs yet: 66 templates and 100 hard negatives are still cleaner than real enterprise logs with schema drift and undocumented exceptions.
- Model and threshold sensitivity: first-token `log_odds` thresholds shift across model families and prompts. Always recalibrate on a separate `cal` split.
- Reproduce:
  ```bash
  ollama pull all-minilm && ollama pull gemma4:e2b && ollama pull gemma4:e4b
  PYTHON=python3 ./benchmarks/text/run_exp07.sh
  ```

---

## 6. Related Work

None of these individual pieces are new. The point here is checking how they behave together on one local machine against fair baselines:

- LLM cascades and routing: FrugalGPT (Chen et al., 2023) introduced sequential cheap-to-expensive cascades. AutoMix (Aggarwal/Madaan et al., NeurIPS 2024) added self-verification with a POMDP router. RouteLLM (Ong et al., LMSYS, 2024) trained upfront classifiers on preference data and noted the same problem I hit: sequential cascades can hurt latency compared to direct routing.
- Chain-of-thought overthinking: *Mind Your Step (by Step)* (Liu et al., 2024/2025) showed CoT degrades tasks where deliberate verbalization hurts humans. *When More Thinking Hurts* (2026) documented reasoning models flipping correct answers under larger token budgets. Google DeepMind's TRACE (2026) tied overthinking to over-verification loops, and Reasoning Dynamics work (2025) explored mid-stream early stopping.
- First-token logprob calibration: *Calibrate Before Use* (Zhao et al., ICML 2021) showed uncalibrated prompt logits shift with label and template priors. That matches the gap between my uncalibrated Tier-2 (`log_odds >= 0.0`, 47.0% hard-negative FPR) and `cal`-calibrated `policy_prompted_e4b` (`log_odds >= 12.37`, 6.0%).
- Security log filtering and separate model-architecture work: Sigma rules, Cribl, and two-stage pre-filters (like Datadog Bits AI's Mambark SSM filter) handle structured fields cheaply. Internal sparsity/memory papers like Differential Transformer (Ye et al., ICLR 2025), Titans (Behrouz et al., 2025), and BitNet b1.58 (Ma et al., 2024) work inside model weights and sit outside this Layer-1 repo.

---

## 7. Next Step: Real Streams

Longer term, the idea behind inhibitory-first AI is pushing surprise gating into small cache-resident weights with ternary quantization and subtractive attention. None of that is built here.

Before writing more code, I want to see how this behaves on real streams in three places:
1. Air-gapped or zero-egress VPCs where cloud LLM APIs are banned and per-node GPUs are not budgeted.
2. High-volume AI-agent or MCP tool-call traces where regex misses paraphrased breaches and calling an LLM per call breaks latency or cost limits.
3. Compliance and audit trails (such as EU AI Act Art. 50, SOC2, or HIPAA) that need reproducible records of why an event was flagged or skipped.

If you deal with one of those streams, open the [Benchmark Your Own Anonymized Stream](https://github.com/kirill-developer/token0-watchdog/issues/new?template=real-world-stream.yml) issue template. If you cannot post log shapes publicly, use the contact email on my GitHub profile (or open a metadata-only GitHub Discussion), run the offline container inside your own VPC, and share only the summary metrics JSON.
