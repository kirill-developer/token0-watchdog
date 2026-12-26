# Layer-1 Architecture & Honest Limitations

This document describes **only what is actually implemented and tested in `src/nonattention/`**. There is no custom neural architecture, ternary runtime, or GPU dependency here.

## Core Idea

Instead of waking a local LLM on every incoming event and letting it emit chain-of-thought reasoning tokens, I split inference into two cheap inhibitory stages:

1. **Sensory inhibition (when to wake):**
   - **Text / audit logs (`src/nonattention/memory/`, `src/nonattention/routers/`, `src/nonattention/watchdog/`):** Embed each normalized event once on CPU (`all-minilm` via Ollama) and compare against:
     - an online `RoutinePrototypeBank` (novelty score against familiar routine clusters), and
     - an `EmbeddingConstraintTable` holding active policy embeddings (selecting the top-`k` candidate policies).
   - **Vision frames (`src/nonattention/vision/pixel_gate.py`):** Downsampled `64×64` grayscale L1 diff with a configurable safety heartbeat (`heartbeat_sec`).
2. **Cognitive inhibition (how much to think):**
   - When a wake fires, query the local open-weight model (`gemma4:e2b` / `gemma4:e4b`) with `think: false`, `num_predict: 1`, `temperature: 0.0`, `logprobs: true`, `top_logprobs: 10`.
   - Compute continuous Token-0 salience:

     `log_odds = ln((p_escalate + 1e-9) / (p_pass + 1e-9))`

   - Only call `/api/chat` to generate a concise 1-sentence audit explanation when `ESCALATE` actually triggers.

```mermaid
flowchart TD
    E["Incoming Event (CloudTrail / K8s / Agent Trace)"] --> S0["Stage 0: CPU Embed + Prototype Novelty + Top-k Policies"]
    S0 -->|"Familiar & Low Policy Similarity"| SKIP["Skip (0 LLM Calls)"]
    S0 -->|"Novel Wake or Periodic Pulse"| T1["Tier 1: gemma4:e2b Token-0 Log-Odds (think=false, 1 token)"]
    T1 -->|"ESCALATE (obvious anomaly)"| A1["Emit Alert"]
    T1 -->|"PASS but Novel / Policy Candidate"| Q["Deferred Tier-2 Batch Queue"]
    Q --> T2["Tier 2: Batched gemma4:e4b Multi-Policy Token-0 Screen"]
    T2 -->|"PASS"| DONE["Drop / Log Summary"]
    T2 -->|"ESCALATE"| EXP["1-Sentence Audit Explanation (/api/chat)"]
    EXP --> A2["Emit Policy Alert (ID + Reason + Signals)"]
```

## Why Tier-2 Is Batched

In my earlier Exp 06 test on a 16 GB Apple M1, alternating `gemma4:e2b` and `gemma4:e4b` per event forced Ollama to reload 7-9 GB weights repeatedly across unified memory, making the cascade 7.4x slower and +480% higher energy than calling `e2b` on every event. Deferring Tier-2 candidates into a contiguous batch (`batch_size=32` by default in `ComplianceWatchdog`) stopped that weight-swap thrashing.

## Honest Trade-Offs & Limitations

- **Open-weight local models only:** Token-0 `logprobs` + `think: false` require local/self-hosted runtimes (Ollama, vLLM, llama.cpp). Closed frontier APIs hide reasoning logprobs.
- **Model & tokenizer sensitivity:** `log_odds` thresholds depend on the model family, prompt template, and log schema. Always calibrate on a separate `cal` split before evaluating.
- **Where deterministic rules still win:** For structured fields (exact CloudTrail APIs, CIDR blocks, port numbers, numeric thresholds), Sigma/regex runs in `<0.1 ms` with zero false positives and zero model dependencies. Use the cascade only for paraphrased, unstructured, or ambiguous natural-language policies.
- **Legacy `CONCEPT_LEXICON`:** `src/nonattention/memory/lsh_constraints.py` retains a legacy `SemanticHashTable` with a static lexicon purely for reproducing historical Exp 04 unit tests. It is **never** imported by `ComplianceWatchdog`, `Stage0NotAttentionGate`, or the `Exp 07` benchmark.
- **Hardware validation:** Live measurements so far were gathered on a single Apple M1 (16 GB). Linux x86/GPU VPC throughput and real enterprise log messiness remain unvalidated.
