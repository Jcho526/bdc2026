# Build argument to switch base image (CPU / GPU)
# CPU (default): docker build -t bdc2026 .
# GPU: docker build --build-arg BASE_IMAGE=nvidia/cuda:12.8.0-runtime-ubuntu24.04 -t bdc2026 .
ARG BASE_IMAGE=python:3.12-slim-bookworm

FROM ${BASE_IMAGE} AS base

# -------------------------------------------------------------------
# When using nvidia/cuda base, install Python 3.12 (not pre-installed)
# When using python:slim base, Python is already there
# -------------------------------------------------------------------
RUN set -eux; \
    if ! command -v python3 >/dev/null 2>&1; then \
        echo "==> Installing Python 3.12 on CUDA base image..."; \
        apt-get update && \
        apt-get install -y --no-install-recommends \
            python3.12 \
            python3.12-venv \
            ca-certificates \
        && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
        && ln -sf /usr/bin/python3.12 /usr/bin/python \
        && rm -rf /var/lib/apt/lists/*; \
    else \
        echo "==> Python already installed: $(python3 --version)"; \
    fi

# -------------------------------------------------------------------
# Install system build dependencies + TA-Lib C library
# -------------------------------------------------------------------
RUN set -eux; \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        wget \
        ca-certificates \
    && wget -q http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz \
    && tar -xzf ta-lib-0.4.0-src.tar.gz \
    && cd ta-lib \
    && ./configure --prefix=/usr \
    && make -j"$(nproc)" \
    && make install \
    && ldconfig \
    && cd / \
    && rm -rf ta-lib ta-lib-0.4.0-src.tar.gz \
    # Clean up build toolchain (keep runtime libs only)
    && apt-get purge -y build-essential wget \
    && apt-get autoremove -y --purge \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------------------------
# Install uv (fast Python package manager)
# -------------------------------------------------------------------
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# -------------------------------------------------------------------
# Working directory
# -------------------------------------------------------------------
WORKDIR /app

# -------------------------------------------------------------------
# Install Python dependencies (layer cached unless lock file changes)
# -------------------------------------------------------------------
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen && uv cache clean

# -------------------------------------------------------------------
# Copy project source code
# -------------------------------------------------------------------
COPY . .

# -------------------------------------------------------------------
# Set up environment
# -------------------------------------------------------------------
ENV PATH="/app/.venv/bin:$PATH"
ENV LD_LIBRARY_PATH="/usr/lib:/usr/local/lib:$LD_LIBRARY_PATH"
# Fix PyTorch CUDA: ensure it can find libcudnn / libcublas at runtime
ENV CUDA_HOME="/usr/local/cuda"

# Create runtime directories (model trained from scratch at runtime)
RUN mkdir -p /app/output /app/model

# -------------------------------------------------------------------
# Keep container alive — train/predict are invoked manually or via run.sh
# -------------------------------------------------------------------
CMD ["sleep", "infinity"]
