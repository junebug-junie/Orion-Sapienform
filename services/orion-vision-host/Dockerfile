FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Without this, CUDA_VISIBLE_DEVICES=<N> does NOT reliably select nvidia-smi's
# GPU N: the CUDA runtime's own device enumeration defaults to
# FASTEST_FIRST, which can (and, live-verified on a 7-GPU host 2026-08-25,
# does) differ from nvidia-smi's PCI-bus-order index. CUDA_VISIBLE_DEVICES=4
# on that host silently landed torch on a V100-16GB, not nvidia-smi's index-4
# P100 -- caught by comparing `torch.cuda.get_device_name(0)` against
# `nvidia-smi`'s listing for the same physical machine, not by trusting the
# env var took effect. `orion-vllm-host` and `orion-llamacpp-host` already
# set this defensively in their own Python launch code
# (`env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")`); orion-vision-host
# had no equivalent, so this was silently dormant on any single-GPU host
# (nvidia-smi order is trivially correct with only one card) and only
# surfaces on a multi-GPU deploy. Baked into the image as a correctness
# requirement, not a preference -- CUDA_VISIBLE_DEVICES is meaningless
# without it. This alone is NOT the only guard: docker-compose `environment:`
# entries take precedence over a Dockerfile ENV default for the same key, so
# services/orion-vision-host/docker-compose.yml also pins this literally
# (not ${CUDA_DEVICE_ORDER}-interpolated) so a future .env adding this key
# can't silently override it either. Review that file's comment on the same
# line before assuming this ENV alone is unconditionally load-bearing.
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID

# System deps
RUN apt-get update && apt-get install -y \
    python3 python3-pip curl \
    libgl1 libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip

# Install CUDA torch wheels explicitly (avoid CPU torch)
RUN pip3 install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cu121

# App deps
COPY services/orion-vision-host/requirements.txt ./requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# OSNet shadow body vector weights (app/osnet_shadow.py, 2026-10-16). OSNet-AIN
# x1.0, Torchreid model zoo multi-source checkpoint, classifier head stripped,
# as published at a pinned revision of huggingface.co/LibreYOLO/LibreReID-osnet
# (MIT). Not in git. The build fails if the bytes do not match the pinned
# sha256; app/osnet_shadow.py checks the same hash again before loading.
ARG OSNET_WEIGHTS_URL=https://huggingface.co/LibreYOLO/LibreReID-osnet/resolve/5c7c20e54ccf80c9889a64020748f148ad5f7634/osnet_ain_x1_0.pt
ARG OSNET_WEIGHTS_SHA256=34c24e98b6b70c8b62480f846fd0d581aa2fd1535bc0276aecf1f10430b731d1
RUN mkdir -p /app/models/osnet \
    && curl -fsSL --retry 3 "$OSNET_WEIGHTS_URL" -o /app/models/osnet/osnet_ain_x1_0.pt \
    && echo "$OSNET_WEIGHTS_SHA256  /app/models/osnet/osnet_ain_x1_0.pt" | sha256sum -c -

# AdaFace shadow face vector (app/adaface_shadow.py, 2026-12-23): IR-101 weights and the network code that loads
# them, from a pinned revision of huggingface.co/minchul/cvlface_adaface_ir101_webface12m. Non-commercial research
# terms. Not in git. Same two hashes are checked again before the code runs.
ARG ADAFACE_BASE_URL=https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/54f602a0737bd1ee4a4e7e9fd089a485f397fefd
ARG ADAFACE_WEIGHTS_SHA256=2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56
ARG ADAFACE_CODE_SHA256=e31be55c60b538c15151887e911b7535e2f0e1114a13427ba06483e1cd2a63f9
RUN mkdir -p /app/models/adaface/models/iresnet \
    && curl -fsSL --retry 3 "$ADAFACE_BASE_URL/model.safetensors" -o /app/models/adaface/model.safetensors \
    && curl -fsSL --retry 3 "$ADAFACE_BASE_URL/models/iresnet/model.py" -o /app/models/adaface/models/iresnet/model.py \
    && echo "$ADAFACE_WEIGHTS_SHA256  /app/models/adaface/model.safetensors" | sha256sum -c - \
    && echo "$ADAFACE_CODE_SHA256  /app/models/adaface/models/iresnet/model.py" | sha256sum -c -

# Copy service code + Orion libs
COPY services/orion-vision-host/app ./app
COPY orion ./orion

# scripts/ (enroll_identity_face.py, publish_test_task.py, tap_artifacts.py,
# verify_cortex_vision.py) -- real bug, caught live 2026-08-26: this
# directory was never copied into the image at all, so the README's own
# documented `docker exec ... python3 scripts/enroll_identity_face.py`
# enrollment path silently could not work against any real deployment.
COPY services/orion-vision-host/scripts ./scripts

# Copy ROOT config into image (no volume mount)
COPY config/vision_profiles.yaml /app/config/vision_profiles.yaml
# Camera zones for crop embeddings (app/crop_embeddings.py). orion/vision/
# zones.py resolves /app/config/vision_zones.yaml by default; if this file is
# missing the host embeds NO crops (fail closed), so it must ship in the image.
COPY config/vision_zones.yaml /app/config/vision_zones.yaml

EXPOSE 6600
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "6600"]

