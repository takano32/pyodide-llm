# Multi-stage Dockerfile for pyodide-llm (T940):
# Stage 1 builds WASM kernels, bundled models, and Vite dist/ assets.
# Stage 2 serves dist/ via Python stdlib COI server as a non-root user.
FROM node:26-slim AS builder

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends make ca-certificates curl python3 python3-numpy python3-sentencepiece \
    && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN make models kernels && npm run build

FROM python:3.14-slim AS runtime

WORKDIR /app
RUN useradd --system --create-home --uid 10001 appuser

COPY --from=builder --chown=appuser:appuser /app/dist /app/dist
COPY --from=builder --chown=appuser:appuser /app/scripts/serve_dist.py /app/scripts/serve_dist.py

USER appuser
ENV HOST=0.0.0.0 PORT=8080 DIST_ROOT=/app/dist
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["python3", "-c", "import os, urllib.request; port=os.environ.get('PORT','8080'); r=urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=3); assert r.status==200 and r.headers.get('Cross-Origin-Opener-Policy')=='same-origin' and r.headers.get('Cross-Origin-Embedder-Policy')=='require-corp'"]

CMD ["python3", "/app/scripts/serve_dist.py"]
