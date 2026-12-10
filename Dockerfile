FROM pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# A imagem base é "externally managed" (PEP 668); dentro do container é seguro.
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY . .

# O volume do RunPod é montado em /runpod-volume. Os modelos precisam estar
# lá antes do primeiro job (scripts/download_models.py).
ENV HF_HOME=/runpod-volume/huggingface-cache \
    MODEL_ROOT=/runpod-volume/models \
    OUTPUT_DIR=/runpod-volume/outputs \
    QWEN_MODEL=2.1-turbo \
    QWEN_QUANTIZATION=none \
    QWEN_ALLOW_DOWNLOAD=0

CMD ["python", "-u", "handler.py"]
