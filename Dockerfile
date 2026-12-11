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

# ---------------------------------------------------------------------------
# Pesos embutidos na imagem (sem network volume), no mesmo layout do LTX-2:
#   /workspace/models/Qwen-Image/          (20B, texto→imagem)
#
# Só o repo de texto: 53,7 GB. Com a base (~12 GB) a imagem fica ~66 GB, dentro
# do limite de 80 GB do RunPod. O Edit-2509 (53,8 GB) não cabe aqui.
#
# Esta camada vem ANTES do código de propósito: mudanças em handler.py não
# obrigam a baixar os 54 GB de novo no rebuild.
# ---------------------------------------------------------------------------
ENV MODEL_ROOT=/workspace/models

COPY scripts/download_models.py /tmp/download_models.py
RUN python /tmp/download_models.py --root /workspace/models --which text \
    && rm -rf /root/.cache/huggingface /tmp/download_models.py

COPY . .

ENV HF_HOME=/workspace/hf-cache \
    OUTPUT_DIR=/workspace/outputs \
    QWEN_MODEL=2.0 \
    QWEN_ALLOWED_MODES=text2image,img2img,inpaint \
    QWEN_QUANTIZATION=none \
    QWEN_ALLOW_DOWNLOAD=0

CMD ["python", "-u", "handler.py"]
