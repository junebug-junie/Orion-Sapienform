#!/usr/bin/env python3
"""Step 2 of the face model trial: AdaFace vectors for the bundle's face pictures.

Finds five face points with MTCNN, warps the face to the 112 px layout AdaFace was trained on, and
writes <bundle>/ada.npz: emb (unit vectors, NaN where no face was found) and qual (the vector's
length before scaling, which AdaFace ties to picture quality). CPU, no network.

    python3 evals/face_model_trial/embed.py <bundle dir> <adaface dir>

<adaface dir> is a download of huggingface.co/minchul/cvlface_adaface_ir101_webface12m. Both files
used are checked against a pinned sha256 before they are loaded. Terms: non-commercial research.
Runs in the orion-vision-host image (torch, facenet-pytorch, opencv).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

PINNED = {
    "model.safetensors": "2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56",
    "models/iresnet/model.py": "e31be55c60b538c15151887e911b7535e2f0e1114a13427ba06483e1cd2a63f9",
}
# Where the eyes, nose and mouth corners sit in the 112 x 112 training layout (ArcFace template).
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def check_pins(root: Path) -> None:
    for name, want in PINNED.items():
        got = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{name}: sha256 {got}, expected {want}. Not loading it.")


def load_adaface(root: Path):
    from safetensors.torch import load_file

    check_pins(root)
    # The published module imports a FLOP counter that is not installed here and not needed.
    source = (root / "models/iresnet/model.py").read_text().replace("from fvcore.nn import flop_count", "")
    ns: dict = {"__name__": "adaface_iresnet"}
    exec(compile(source, "adaface_iresnet", "exec"), ns)  # noqa: S102 - hash checked above
    net = ns["IR_101"]((112, 112))
    state = {re.sub(r"^(model\.)?net\.", "", k): v for k, v in load_file(str(root / "model.safetensors")).items()}
    net.load_state_dict(state, strict=True)
    return net.eval()


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    import cv2
    import torch
    from facenet_pytorch import MTCNN
    from PIL import Image

    out = Path(sys.argv[1])
    meta = json.loads((out / "meta.json").read_text())["meta"]
    net = load_adaface(Path(sys.argv[2]))
    finder = MTCNN(keep_all=False, device="cpu", min_face_size=20, thresholds=[0.5, 0.6, 0.6])
    emb = np.full((len(meta), 512), np.nan, np.float32)
    qual = np.full(len(meta), np.nan, np.float32)
    with torch.inference_mode():
        for i, m in enumerate(meta):
            if not m["fthumb"]:
                continue
            image = Image.open(m["fthumb"]).convert("RGB")
            _, prob, points = finder.detect(image, landmarks=True)
            if points is None or prob[0] is None:
                continue
            warp, _ = cv2.estimateAffinePartial2D(np.asarray(points[0], np.float32), TEMPLATE, method=cv2.LMEDS)
            if warp is None:
                continue
            face = cv2.warpAffine(np.asarray(image), warp, (112, 112))
            x = torch.from_numpy(face.copy()).permute(2, 0, 1).float().div(127.5).sub(1)
            v = net(torch.stack([x, x.flip(-1)])).sum(0)
            qual[i] = float(v.norm())
            emb[i] = (v / v.norm()).numpy()
    np.savez(out / "ada.npz", emb=emb, qual=qual)
    print(f"{int(np.isfinite(qual).sum())} of {sum(m['fthumb'] is not None for m in meta)} face pictures embedded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
