#!/usr/bin/env bash
set -euo pipefail

# One-command Exp 07 held-out multi-policy benchmark runner.
# Usage:
#   MOCK=1 ./benchmarks/text/run_exp07.sh          # Fast offline CI smoke (<10s)
#   ./benchmarks/text/run_exp07.sh                 # Live local Ollama run (all-minilm, gemma4:e2b, gemma4:e4b)
#   RESUME=1 ./benchmarks/text/run_exp07.sh        # Resume from per-arm checkpoints in OUT_DIR/arms/

PYTHON="${PYTHON:-python3}"
MOCK="${MOCK:-0}"
RESUME="${RESUME:-0}"
SEED="${SEED:-2027}"
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"

if [ "${MOCK}" = "1" ]; then
  DATA_DIR="${DATA_DIR:-/tmp/exp07_mock_data}"
  OUT_DIR="${OUT_DIR:-/tmp/exp07_mock_out}"
  EXTRA_FLAGS="--mock"
else
  DATA_DIR="${DATA_DIR:-benchmarks/text/data/exp07}"
  OUT_DIR="${OUT_DIR:-benchmarks/results/exp07}"
  EXTRA_FLAGS=""
fi

if [ "${RESUME}" = "1" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --resume"
fi

export PYTHONPATH="src:.${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON}" -m benchmarks.text.exp07_dataset \
  --out-dir "${DATA_DIR}" \
  --seed "${SEED}"

# shellcheck disable=SC2086
"${PYTHON}" -u -m benchmarks.text.run_exp07_benchmark \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --host "${OLLAMA_HOST}" \
  --seed "${SEED}" \
  ${EXTRA_FLAGS}
