# syntax=docker/dockerfile:1
# Backend: FastAPI + scheduler + CPU inference. Build context: paper_trading/ ; the production
# strategy code comes from the repository through named contexts (see compose): `src` holds
# crypto_quant, `research` holds research.serving (TCN features and network).
FROM python:3.14-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /repo/paper_trading/backend
# 1. dependencies (CPU-only torch from the pytorch CPU index, pinned by uv.lock)
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
# 2. code: crypto_quant and research.serving (imported in place, never modified), the app, the model package
COPY --from=src crypto_quant /repo/src/crypto_quant
COPY --from=research __init__.py /repo/research/__init__.py
COPY --from=research serving /repo/research/serving
COPY backend/paper_trading ./paper_trading
COPY model_packages /repo/paper_trading/model_packages
RUN useradd --create-home --uid 10001 paper && mkdir -p /data/var && chown paper /data/var
USER paper
ENV PT_VAR_DIR=/data/var PT_HOST=0.0.0.0 PT_PORT=8000 PT_DEVICE=cpu
EXPOSE 8000
VOLUME ["/data/var"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD [".venv/bin/python", "-m", "paper_trading", "serve"]
