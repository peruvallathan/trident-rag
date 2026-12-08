FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TRIDENT_DATA_DIR=/data

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 trident && mkdir /data && chown trident /data

WORKDIR /app
COPY requirements.txt requirements-media.txt ./
ARG WITH_MEDIA=false
RUN pip install -r requirements.txt && if [ "$WITH_MEDIA" = "true" ]; then pip install -r requirements-media.txt; fi

COPY trident ./trident
COPY app.py ./
COPY .streamlit ./.streamlit
USER trident
VOLUME /data
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://localhost:8000/healthz || curl -fsS http://localhost:8501/_stcore/health || exit 1

# default: the API. The compose file overrides the command for the UI.
CMD ["uvicorn", "trident.api:app", "--host", "0.0.0.0", "--port", "8000"]
