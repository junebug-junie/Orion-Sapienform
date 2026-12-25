# The hunch trial's own environment. Nothing in the mesh uses it. torch 2.7.0 + CUDA 12.6 still carries the
# V100's kernels (sm_70). Versions are Memorilla's own pins, without vLLM. No weights, no Memorilla code.
FROM pytorch/pytorch:2.7.0-cuda12.6-cudnn9-runtime
RUN pip install --no-cache-dir transformers==4.53.3 datasets==4.1.1 "pyarrow>=21,<26" "numpy>=1.26,<2" \
    "safetensors>=0.5.3" "pydantic>=2,<3" httpx redis pyyaml tzdata pytest
WORKDIR /repo
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HOME=/tmp
ENTRYPOINT ["python"]
