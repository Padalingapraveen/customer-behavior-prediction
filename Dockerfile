FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/home/appuser

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home appuser

COPY requirements.txt ./requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --cache-dir /root/.cache/pip \
    --timeout 120 \
    --retries 5 \
    --progress-bar off \
    -r requirements.txt \
    && python -m pip check

COPY --chown=10001:10001 api/ ./api/
COPY --chown=10001:10001 frontend/ ./frontend/
COPY --chown=10001:10001 src/ ./src/
COPY --chown=10001:10001 config/ ./config/
RUN mkdir -p /app/data /app/models_artifacts \
    && chown 10001:10001 /app/data /app/models_artifacts

USER 10001:10001
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
