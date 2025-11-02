# Multi-stage Dockerfile for LLM Fine-Tuning Pipeline
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Install the package
RUN pip install -e .

# Expose API port
EXPOSE 8000

# Default command (can be overridden)
CMD ["python", "serve.py", "--model_path", "/app/models/final_model", "--host", "0.0.0.0", "--port", "8000"]


# Training stage
FROM base AS training

CMD ["python", "train.py", "--config", "config/config.yaml"]


# Inference/API stage
FROM base AS inference

CMD ["python", "serve.py", "--model_path", "/app/models/final_model", "--host", "0.0.0.0", "--port", "8000"]
