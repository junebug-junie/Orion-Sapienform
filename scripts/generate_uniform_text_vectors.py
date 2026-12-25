#!/usr/bin/env python3
"""Regenerate orion/vision/uniform_text_vectors.json (the text side of the uniform veto).
One-off: needs torch + transformers + the SigLIP weights, so run it inside the
orion-vision-host image, as scripts/generate_age_band_text_vectors.py does:

    docker run --rm -v "$PWD:/repo" -v /mnt/telemetry/models/hf:/hf:ro \
      -e HF_HOME=/tmp/hf --entrypoint python3 orion-vision-host-vision-host \
      /repo/scripts/generate_uniform_text_vectors.py --cache-dir /hf/transformers

The sql-writer never loads a model: it reads the committed JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.vision.uniform_read import TEXT_VECTORS_PATH, UNIFORM_MODEL_ID, UNIFORM_PROMPTS, prompt_hash  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=str(TEXT_VECTORS_PATH))
    args = ap.parse_args()
    import torch
    from transformers import AutoProcessor, SiglipModel

    model = SiglipModel.from_pretrained(UNIFORM_MODEL_ID, cache_dir=args.cache_dir).eval()
    proc = AutoProcessor.from_pretrained(UNIFORM_MODEL_ID, cache_dir=args.cache_dir)
    out = {"model_id": UNIFORM_MODEL_ID, "prompt_hash": prompt_hash()}
    with torch.no_grad():
        for kind, prompts in UNIFORM_PROMPTS.items():
            f = model.get_text_features(**proc(text=list(prompts), padding="max_length", return_tensors="pt"))
            f = f / f.norm(dim=-1, keepdim=True)
            m = f.mean(dim=0)
            out[kind] = [round(float(x), 7) for x in (m / m.norm()).tolist()]
    Path(args.out).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.out} dim={len(out['uniform'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
