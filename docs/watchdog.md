# Compliance Watchdog CLI & Docker Guide

`nonattention-watchdog` is a CPU-only reference CLI that streams AWS CloudTrail, Kubernetes Audit, AI-Agent tool trace, or plain-text JSONL logs against a YAML catalog of active policies.

## Installation

```bash
pip install -e ".[bench]"
# Or without editable install:
export PYTHONPATH="src:."
```

## Offline Quickstart (`--mock`, No Ollama)

```bash
nonattention-watchdog \
  --policies examples/enterprise_policies.yaml \
  --input examples/sample_enterprise_stream.jsonl \
  --mock \
  --alerts-out /tmp/watchdog_alerts.jsonl \
  --report-out /tmp/watchdog_report.md \
  --metrics-out /tmp/watchdog_metrics.json
```

Read from `stdin`:

```bash
cat examples/sample_enterprise_stream.jsonl | nonattention-watchdog \
  --policies examples/enterprise_policies.yaml \
  --input - \
  --mock \
  --quiet
```

## Live Local Ollama Run

```bash
ollama pull all-minilm
ollama pull gemma4:e2b
ollama pull gemma4:e4b

nonattention-watchdog \
  --policies examples/enterprise_policies.yaml \
  --input examples/sample_enterprise_stream.jsonl \
  --alerts-out results/watchdog_alerts.jsonl \
  --report-out results/watchdog_report.md \
  --metrics-out results/watchdog_metrics.json
```

## Policy YAML Format

See [examples/enterprise_policies.yaml](../examples/enterprise_policies.yaml) and [examples/exp07_policies.yaml](../examples/exp07_policies.yaml):

```yaml
policies:
  - id: CT-01
    name: EU Data Residency
    rule: "EU personal data stored in S3 buckets must never be copied outside EU regions."
    severity: critical
    owner: privacy-sec@example.invalid
    domains: [cloudtrail]
    enabled: true
```

`PyYAML` is installed by default, and `policy_loader.py` also includes a stdlib fallback parser for simple policy lists.

## Docker & Docker Compose

### Standalone CPU-Only Container (`--mock`)

```bash
docker build -t nonattention-watchdog:0.1.0 .
mkdir -p ./results && chmod 0777 ./results
docker run --rm -v "$(pwd)/results:/app/results" nonattention-watchdog:0.1.0 \
  --policies /app/examples/enterprise_policies.yaml \
  --input /app/examples/sample_enterprise_stream.jsonl \
  --mock \
  --alerts-out /app/results/alerts.jsonl \
  --report-out /app/results/report.md \
  --metrics-out /app/results/metrics.json
```

### Connecting to Host Ollama

```bash
mkdir -p ./results
UID=$(id -u) GID=$(id -g) docker compose up watchdog
```

### Optional Bundled Ollama Profile

```bash
docker compose --profile ollama up -d ollama
docker compose --profile ollama exec ollama ollama pull all-minilm
docker compose --profile ollama exec ollama ollama pull gemma4:e2b
docker compose --profile ollama exec ollama ollama pull gemma4:e4b
UID=$(id -u) GID=$(id -g) docker compose --profile ollama run --rm watchdog-ollama
```

> **Security note:** Do not expose Ollama's port `11434` on public interfaces. Always run against anonymized data when testing or sharing metrics.
