# Web app image for Cloudflare Containers (see deploy/cloudflare/README.md).
# Built from the repository root:  docker build -f deploy/cloudflare/Dockerfile .
# PySR (Julia) is left out; everything else in the usde extra is included.

FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM python:3.13-slim-bookworm
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    UNDE_DATA_DIR=/data \
    NUMBA_CACHE_DIR=/tmp/numba
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra usde
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev --extra usde
COPY --from=web /web/dist ./web/dist
EXPOSE 8080
CMD ["/app/.venv/bin/unde", "serve", "--host", "0.0.0.0", "--port", "8080"]
