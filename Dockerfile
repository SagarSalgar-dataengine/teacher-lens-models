# Teacher Lens API: lesson video -> speech + board timeline; board reader (VLM). Needs an NVIDIA GPU (>= 6 GB free)
# and the NVIDIA container toolkit on the host. Speech and board OCR come from our ASR and OCR services (ASR_URL,
# OCR_URL): this image only holds the board tracker and the VLM.
#   ./deploy/prepare.sh                      (copies our LoRA adapter into models/ft_v3; not in git, 108 MB)
#   docker build -t teacher-lens:1.0 .
#   docker run -d --gpus all --name lens -p 7868:7868 -v lens-api:/app/api \
#          -e ASR_URL=http://asr:7865 -e OCR_URL=http://ocr:7866 -e ASR_KEY=... -e OCR_KEY=... teacher-lens:1.0
FROM python:3.12-slim-bookworm

# ffmpeg: audio + frames out of the video. gcc / libc: Triton (used by the VLM kernels) compiles a small helper at run time
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/opt/hf TORCH_HOME=/opt/torch
WORKDIR /app

# the exact packages of the environment the service was measured in (torch 2.14.1 + CUDA 13 wheels, unsloth, ...)
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# public models, fetched once at build time so the container never downloads at run time:
#   Qwen3.5-2B (Alibaba, Apache-2.0): the VLM base; DeepLabV3-ResNet101 (torchvision, BSD-3): the person mask
RUN python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.5-2B')" \
    && python -c "import torchvision.models.segmentation as S; S.deeplabv3_resnet101(weights=S.DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1)" \
    && chmod -R a+rX /opt/hf /opt/torch
ENV HF_HUB_OFFLINE=1

# ours: the LoRA adapter (ft_v3) and the code
COPY models/ft_v3/ models/ft_v3/
COPY lens/ lens/
COPY vlm/ vlm/

# keys (hashes only), the service keys for ASR / OCR, and the usage log live in /app/api: mount a volume there
RUN mkdir -p api && useradd -r -m -u 10001 app && chown -R app /app
USER app

EXPOSE 7868
# ASR_URL / OCR_URL: our speech and OCR services. ASR_KEY / OCR_KEY: their keys (or files api/asr_key, api/ocr_key).
# ALLOW_FROM: who may connect besides the container itself (the reverse proxy). PROXY_PREFIX: the public path (/lens).
ENV ASR_URL=http://asr:7865 OCR_URL=http://ocr:7866 VLM_ADAPTER=/app/models/ft_v3 LENS_WORK=/tmp \
    ALLOW_FROM="" PROXY_PREFIX=/lens
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7868/v1/health', timeout=4)"
CMD ["python", "-m", "lens.api", "--port", "7868", "--host", "0.0.0.0"]
