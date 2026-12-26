# Pure CPU-only Compliance Watchdog container (zero PyTorch/CUDA/pytest runtime dependencies)
FROM python:3.11.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_HOST=http://host.docker.internal:11434

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY examples /app/examples
COPY configs /app/configs

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 watchdog \
    && mkdir -p /app/results \
    && chown -R watchdog:watchdog /app \
    && chmod 0777 /app/results

USER watchdog

ENTRYPOINT ["nonattention-watchdog"]
CMD ["--policies", "/app/examples/enterprise_policies.yaml", "--input", "/app/examples/sample_enterprise_stream.jsonl", "--mock"]
