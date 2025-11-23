# Use a multi-stage build to keep the final image size small
FROM python:3.11-slim AS builder

# Install build dependencies for pysam (htslib) and uv
RUN apt-get update && apt-get install -y \
    build-essential \
    libbz2-dev \
    liblzma-dev \
    zlib1g-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install uv

# Create a virtual environment and install dependencies
WORKDIR /app
COPY pyproject.toml .
COPY README.md .
COPY src/ src/

# Create venv and install project
RUN uv venv .venv
# Activate venv for subsequent commands
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Install dependencies and the project itself
RUN uv pip install .

# Runtime stage
FROM python:3.11-slim

# Install runtime libraries for htslib (needed by pysam)
RUN apt-get update && apt-get install -y \
    libbz2-1.0 \
    liblzma5 \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the virtual environment from the builder stage
COPY --from=builder /app/.venv /app/.venv

# Set environment variables to use the venv
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Entrypoint
ENTRYPOINT ["python", "-m", "snvlfdr.cli"]
CMD ["--help"]
