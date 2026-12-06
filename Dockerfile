ARG RECICLA_SIGLIP2_SOURCE=download

FROM python:3.11-slim-bookworm AS siglip2-preparation
WORKDIR /download
COPY recicla/model_assets.py .

FROM siglip2-preparation AS siglip2-download
RUN python model_assets.py /model

FROM siglip2-preparation AS siglip2-local
COPY models/ /model/
RUN python model_assets.py /model --require-local-weights

FROM siglip2-${RECICLA_SIGLIP2_SOURCE} AS siglip2-assets

FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    RECICLA_MODEL_DIR=/opt/recicla/siglip2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY app.py evaluate.py docker_start.py ./
COPY recicla/ ./recicla/
COPY config/sede.json ./config/
COPY .streamlit/config.toml ./.streamlit/
COPY --from=siglip2-assets /model /opt/recicla/siglip2

RUN useradd --create-home --user-group --uid 10001 recicla \
    && mkdir -p /app/.recicla \
    && chown recicla:recicla /app/.recicla

USER recicla

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]

CMD ["python", "docker_start.py"]
