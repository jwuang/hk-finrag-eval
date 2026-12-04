FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --user-group --uid 1000 finrag \
    && install -d -o finrag -g finrag /app/data /app/results \
        /home/finrag/.cache /home/finrag/.cache/huggingface

RUN python -m pip install --no-cache-dir uv

COPY pyproject.toml .
ARG TORCH_BACKEND=cpu
ARG TORCH_INDEX_URL=""
RUN if [ -n "${TORCH_INDEX_URL}" ]; then \
        UV_HTTP_TIMEOUT=180 uv pip install --system --no-cache --index-strategy unsafe-best-match --extra-index-url "${TORCH_INDEX_URL}" -r pyproject.toml; \
    else \
        UV_HTTP_TIMEOUT=180 uv pip install --system --no-cache --torch-backend="${TORCH_BACKEND}" -r pyproject.toml; \
    fi

COPY src ./src
COPY eval ./eval
RUN uv pip install --system --no-cache --no-deps -e .

USER finrag
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s \
    CMD ["python", "-c", "import json, sys, urllib.request; sys.exit(not json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3))['ready'])"]
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
