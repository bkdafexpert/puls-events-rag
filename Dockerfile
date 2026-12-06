# Image de l'API Puls-Events (FastAPI + LangChain + Faiss + Mistral)
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que uv.lock ne change pas), sans les groupes dev et eval
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-default-groups

COPY src ./src
COPY scripts ./scripts
RUN uv sync --frozen --no-default-groups

# Utilisateur sans privilèges ; data/ et index/ sont montés en volumes (cf. docker-compose.yml)
RUN useradd --create-home app && mkdir -p data index && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "puls_events_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
