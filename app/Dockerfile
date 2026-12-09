# Multi-stage Zero-GPU Dockerfile for PhenoCel Spatial Atlas
# Compatible with Hugging Face Spaces (Docker SDK, CPU free tier: 2 vCPU / 16 GB RAM)
# and local `docker build -f app/Dockerfile -t phenocel-atlas . && docker run -p 7860:7860 phenocel-atlas`

FROM node:22-slim AS frontend-builder

WORKDIR /web
COPY app/web/package*.json ./
RUN npm ci
COPY app/web/ ./
RUN npm run build

FROM python:3.12-slim

RUN useradd -m -u 1000 -s /bin/bash user

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".[ui]"

COPY app/__init__.py app/api.py ./app/
COPY app/data/spatial_v0.1/ ./app/data/spatial_v0.1/
COPY benchmarks/results_v0.1.json benchmarks/s3c_mode_b_cohorts_v0.1.json ./benchmarks/
COPY --from=frontend-builder /web/dist /app/app/web/dist

RUN mkdir -p /home/user/.cache/phenocel/indices \
    && chown -R 1000:1000 /app /home/user

ENV HOME=/home/user \
    PHENOCEL_INDEX_ROOT=/home/user/.cache/phenocel/indices \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=5)"]

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]
