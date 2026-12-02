FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SENTINEL_ROOT=/app \
    SENTINEL_STAGE=all \
    SENTINEL_CUSTOMERS=1200 \
    SENTINEL_DAYS=90 \
    SENTINEL_FRAUD_RATE=0.14 \
    SENTINEL_SEED=42 \
    SENTINEL_SKIP_PDF_IF_MISSING=true

WORKDIR /app

# libgomp1 is required at runtime by LightGBM on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash sentinel

COPY requirements-pipeline.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-pipeline.txt

COPY config ./config
COPY src ./src
COPY data/profiles ./data/profiles

RUN mkdir -p /app/data/synthetic /app/artifacts/models /app/artifacts/reports \
    && chown -R sentinel:sentinel /app
USER sentinel

ENTRYPOINT ["python", "-m", "src.pipeline.runner"]
