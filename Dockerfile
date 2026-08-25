# GPU-enabled image for the av_understand API service.
# Build:  docker build -t av-understand .
# Run:    docker run --gpus all -p 8000:8000 -v hf_cache:/root/.cache/huggingface av-understand
#
# Requires the NVIDIA Container Toolkit on the host (nvidia-container-toolkit)
# so --gpus all can actually reach the GPU from inside the container.

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --break-system-packages -r requirements.txt

COPY . .

# Model weights land here - mount a named volume over this path (see
# docker-compose.yml) so they persist across container restarts/rebuilds
# instead of re-downloading every time.
ENV HF_HOME=/root/.cache/huggingface

# Switch to config/models.server.yaml at runtime for bigger-GPU deployments:
#   docker run -e AV_CONFIG_PATH=config/models.server.yaml ...
ENV AV_CONFIG_PATH=config/models.yaml
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
