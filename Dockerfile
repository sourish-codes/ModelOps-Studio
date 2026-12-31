# syntax=docker/dockerfile:1
FROM node:24-bookworm-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODELOPS_DATA_DIR=/data \
    HOME=/data \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2
WORKDIR /app
RUN groupadd --gid 10001 modelops && \
    useradd --uid 10001 --gid modelops --no-create-home --shell /usr/sbin/nologin modelops && \
    mkdir -p /data && chown modelops:modelops /data
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY modelops/ ./modelops/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist
USER modelops
EXPOSE 8009
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8009/health',timeout=4).close()"]
# Inside the container only. Compose maps this port to the host's loopback.
CMD ["python","-m","modelops.launch","--host","0.0.0.0","--port","8009"]
