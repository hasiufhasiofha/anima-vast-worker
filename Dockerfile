FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CUDA 12.8 wheels work on every driver from 525 on and support Blackwell cards like the RTX 5090
RUN pip install \
    torch==2.9.1+cu128 torchvision==0.24.1+cu128 torchaudio==2.9.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

ARG COMFYUI_VERSION=v0.33.1
RUN curl -fsSL "https://github.com/comfyanonymous/ComfyUI/archive/refs/tags/${COMFYUI_VERSION}.tar.gz" \
        | tar -xz -C /opt \
    && mv "/opt/ComfyUI-${COMFYUI_VERSION#v}" /opt/ComfyUI \
    && pip install -r /opt/ComfyUI/requirements.txt

# The models are baked into the image, so that an instance can start working right after the
# image has been downloaded, which is the part of the startup that vast.ai does not charge for
RUN pip install "huggingface_hub[hf_transfer]"
ARG ANIMA_REVISION=f7382c4bf9d7ffe4ceea593a0adbb470c56dd79b
RUN python3 -c "\
import os, shutil; \
from huggingface_hub import hf_hub_download; \
files = { \
    'split_files/diffusion_models/anima-base-v1.0.safetensors': 'diffusion_models', \
    'split_files/text_encoders/qwen_3_06b_base.safetensors': 'text_encoders', \
    'split_files/vae/qwen_image_vae.safetensors': 'vae', \
}; \
[( \
    os.makedirs('/opt/ComfyUI/models/' + folder, exist_ok=True), \
    shutil.move( \
        hf_hub_download( \
            repo_id='circlestone-labs/Anima', \
            filename=filename, \
            revision=os.environ['ANIMA_REVISION'], \
            local_dir='/tmp/hf', \
        ), \
        '/opt/ComfyUI/models/' + folder + '/' + os.path.basename(filename), \
    ), \
) for filename, folder in files.items()]; \
shutil.rmtree('/tmp/hf', ignore_errors=True)"

COPY worker.py /opt/worker/worker.py

ENV COMFY_DIR=/opt/ComfyUI \
    COMFY_PORT=8188 \
    WORKER_PORT=8288

EXPOSE 8288

ENTRYPOINT ["python3", "-u", "/opt/worker/worker.py"]
