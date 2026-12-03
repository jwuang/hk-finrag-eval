FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --user-group --uid 1000 finrag \
    && install -d -o finrag -g finrag /app/data /app/results

COPY pyproject.toml .
RUN python -m pip install --no-cache-dir uv \
    && uv pip install --system --no-cache --torch-backend=cpu -r pyproject.toml

COPY src ./src
COPY eval ./eval
RUN uv pip install --system --no-cache --no-deps -e .

USER finrag
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s \
    CMD ["python", "-c", "import json, sys, urllib.request; sys.exit(not json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3))['ready'])"]
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
