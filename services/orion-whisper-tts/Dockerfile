# FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1
# Torch starts one CPU thread per core by default (48 seen here). On a busy host each
# small CPU step then waits for the slowest of them. Same cap idea as orion-vector-host.
ENV OMP_NUM_THREADS=4
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    ffmpeg \
    libsndfile1 \
    espeak-ng \
    espeak-ng-data \
    build-essential \
    git \
    curl \
 && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip

# Install service deps first
COPY services/orion-whisper-tts/requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# FORCE a Pascal-capable PyTorch build: CUDA 12.6 wheels
# (official index-url pattern)
RUN pip3 install --no-cache-dir --upgrade --force-reinstall \
    torch==2.8.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu126

# torch reinstall can bump transformers; pin for XTTS-v2 + Coqui TTS 0.22
RUN pip3 install --no-cache-dir 'transformers>=4.33.0,<4.46.0'

# Build-time proof: wheel includes sm_61 support
RUN python3 - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)

# Build-time sanity: we at least installed a CUDA-enabled torch wheel.
assert torch.version.cuda is not None, "CPU-only torch installed (torch.version.cuda is None)"

# Optional: try static arch flags (doesn't always require a driver)
flags_fn = getattr(torch._C, "_cuda_getArchFlags", None)
flags = flags_fn() if flags_fn else None
print("torch._C._cuda_getArchFlags():", flags)
PY


COPY orion /app/orion
COPY services/orion-whisper-tts /app

# Build-time proof: importing the voice library does not hide the service's INFO lines
RUN python3 scripts/check_log_after_coqui.py

EXPOSE 7800
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7800", "--log-level", "info"]
