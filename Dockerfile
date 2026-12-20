# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# libpq is needed at runtime by psycopg2-binary only for some platforms; gcc is not required for wheels
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt setup.py setup.cfg ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY dashboard ./dashboard
COPY scripts ./scripts
COPY sql ./sql
RUN pip install --no-deps -e . && useradd --create-home app && chown -R app /app
USER app

# ---- dashboard (default target) --------------------------------------------
FROM base AS dashboard
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -fs http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

# ---- one-shot batch job: ingest + analysis + feature store -------------------
FROM base AS pipeline
CMD ["tellco-pipeline", "--dump", "data/telecom.sql", "--output-dir", "/app/outputs"]
