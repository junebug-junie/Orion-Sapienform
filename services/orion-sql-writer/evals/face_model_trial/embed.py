#!/usr/bin/env python3
"""Step 2 of the face model trial: AdaFace vectors for the bundle's SAVED face pictures.

Runs the live host's own code on them (services/orion-vision-host/app/adaface_shadow.py): five face points,
the 112 px layout AdaFace was trained on, face plus mirror image. Writes emb (unit vectors, NaN where no face was
found) and qual (the length before scaling, which AdaFace ties to picture quality). CPU, no network.

    python3 services/orion-sql-writer/evals/face_model_trial/embed.py <bundle dir> <adaface dir> [out file]

The out file is ada.npz. For a bundle from ``export.py --live`` it is ada_saved.npz, because ada.npz there already holds
what the camera host measured on the full-size frame. open_set.py --live prints the gap between the two.

<adaface dir> is /app/models/adaface in the orion-vision-host image, or a download of
huggingface.co/minchul/cvlface_adaface_ir101_webface12m. Both files used are checked against a pinned sha256
before they are loaded. Terms: non-commercial research. Runs in the orion-vision-host image (torch,
facenet-pytorch, opencv) with the repo mounted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[3] / "orion-vision-host"), str(HERE.parents[4])]


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 2
    from PIL import Image

    from app.adaface_shadow import FEATURE_DIM, load_adaface

    out = Path(sys.argv[1])
    bundle = json.loads((out / "meta.json").read_text())
    name = sys.argv[3] if len(sys.argv) == 4 else "ada_saved.npz" if bundle.get("live") else "ada.npz"
    meta = bundle["meta"]
    model = load_adaface(Path(sys.argv[2]), "cpu")
    emb = np.full((len(meta), FEATURE_DIM), np.nan, np.float32)
    qual = np.full(len(meta), np.nan, np.float32)
    for i, m in enumerate(meta):
        if not m["fthumb"]:
            continue
        hit = model.embed_faces([Image.open(m["fthumb"])])[0]
        if hit is not None:
            emb[i], qual[i] = hit.vector, hit.norm
    np.savez(out / name, emb=emb, qual=qual)
    print(f"{int(np.isfinite(qual).sum())} of {sum(m['fthumb'] is not None for m in meta)} face pictures embedded -> {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
