# RunPod serverless handler for GOT-OCR-2.0 (StepFun, ~580M params).
# Much faster than olmOCR-7B and specialized for OCR: supports plain,
# format (markdown/LaTeX), fine-grained (box/color), multi-crop, and
# multi-page modes via processor flags rather than freeform prompts.
#
# Base: pytorch 2.8 + cu12.8. PyTorch 2.7 added Blackwell (sm_100/sm_120)
# kernels; 2.8 stabilized them. Required for RunPod workers backed by
# Blackwell GPUs (RTX PRO 6000, B200) — PyTorch <=2.6 fails on those
# with "CUDA capability sm_120 is not compatible". Also runs fine on
# Ampere/Ada/Hopper. No flash-attn wheel: GOT is small enough that
# SDPA is fast. Model is NOT baked; first request downloads ~2 GB.
# Set the endpoint's Dockerfile path to "GOT-OCR/Dockerfile" and build
# context to the "GOT-OCR" subfolder in RunPod.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    TRANSFORMERS_CACHE=/opt/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

WORKDIR /workspace
COPY handler.py /workspace/handler.py
COPY test_input.json /workspace/test_input.json

CMD ["python", "-u", "handler.py"]
