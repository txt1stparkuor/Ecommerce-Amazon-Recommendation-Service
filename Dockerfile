# 1. Multi-stage build: Builder stage to compile C/C++ extensions (scikit-surprise)
FROM python:3.9-slim AS builder

WORKDIR /app

# Install build dependencies needed to compile C extensions (e.g. scikit-surprise)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies list and compile wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# 2. Final stage: Minimal runtime image (~180MB instead of ~1GB standard image)
FROM python:3.9-slim

WORKDIR /app

# Install curl for container health check
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Optimize Python runtime for containers
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Copy application source code
COPY . .

# Internal port for recommendation API
EXPOSE 8000

# Docker healthcheck using the unauthenticated /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -f http://127.0.0.1:8000/api/recommendations/health || exit 1

# Launch with exactly 1 worker to keep RAM usage under ~180MB on micro EC2 instances
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
